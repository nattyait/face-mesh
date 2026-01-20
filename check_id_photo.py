from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any
import math
import numpy as np
import cv2

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# -------------------------
# Config / Result types
# -------------------------
@dataclass
class CheckConfig:
    # Face should be roughly centered (distance from image center <= this fraction of min(w,h))
    max_center_offset_frac: float = 0.12

    # Face box area should be within [min_area_frac, max_area_frac] of image area
    min_face_area_frac: float = 0.10
    max_face_area_frac: float = 0.55

    # Pose limits in degrees (rough)
    max_abs_yaw: float = 15.0
    max_abs_pitch: float = 15.0
    max_abs_roll: float = 15.0

    # Minimum detection confidence
    min_face_confidence: float = 0.5


@dataclass
class CheckResult:
    ok: bool
    reasons: List[str]
    metrics: Dict[str, Any]


# -------------------------
# Math helpers
# -------------------------
def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _euler_from_rotation_matrix(R: np.ndarray) -> Tuple[float, float, float]:
    """
    Convert 3x3 rotation matrix to yaw/pitch/roll (degrees).
    Convention (approx):
      yaw   : rotation around Y axis
      pitch : rotation around X axis
      roll  : rotation around Z axis

    Note: Pose extraction is approximate; acceptable for ID photo checks.
    """
    # Defensive shape
    R = np.asarray(R, dtype=np.float64)
    if R.shape != (3, 3):
        raise ValueError(f"R must be 3x3, got {R.shape}")

    # Using a common yaw-pitch-roll decomposition
    # pitch (x) = atan2(-R[2,1], R[2,2]) or alternative; many conventions exist.
    # Here we use:
    #   yaw   = atan2(R[0,2], R[2,2])
    #   pitch = asin(-R[1,2])
    #   roll  = atan2(R[1,0], R[1,1])
    #
    # This works reasonably for small angles; clamp asin input.
    pitch = math.asin(_clamp(-R[1, 2], -1.0, 1.0))
    yaw = math.atan2(R[0, 2], R[2, 2])
    roll = math.atan2(R[1, 0], R[1, 1])

    return (math.degrees(yaw), math.degrees(pitch), math.degrees(roll))


def _get_pose_from_transform_matrix(mat4x4: List[float]) -> Tuple[float, float, float]:
    """
    mediapipe tasks returns a 4x4 matrix (row-major list length 16).
    Extract rotation part and convert to yaw/pitch/roll degrees.
    """
    M = np.array(mat4x4, dtype=np.float64).reshape(4, 4)
    R = M[:3, :3]
    return _euler_from_rotation_matrix(R)


# -------------------------
# Main checker
# -------------------------
class IDPhotoChecker:
    def __init__(self, model_path: str, cfg: Optional[CheckConfig] = None):
        self.cfg = cfg or CheckConfig()

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=True,
            num_faces=5,  # allow detection of multiple faces (we will reject if >1)
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)

    def check(self, image_bgr: np.ndarray) -> CheckResult:
        h, w = image_bgr.shape[:2]
        img_area = float(w * h)

        # MediaPipe Tasks expects RGB
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

        result = self.landmarker.detect(mp_image)

        reasons: List[str] = []
        metrics: Dict[str, Any] = {"image_w": w, "image_h": h}

        num_faces = len(result.face_landmarks) if result.face_landmarks else 0
        metrics["num_faces"] = num_faces

        if num_faces == 0:
            return CheckResult(ok=False, reasons=["NO_FACE_DETECTED"], metrics=metrics)
        if num_faces > 1:
            return CheckResult(ok=False, reasons=["MULTIPLE_FACES_DETECTED"], metrics=metrics)

        # Single face
        face_landmarks = result.face_landmarks[0]

        # Compute bounding box from landmarks (normalized 0..1)
        xs = [lm.x for lm in face_landmarks]
        ys = [lm.y for lm in face_landmarks]
        x_min_n, x_max_n = min(xs), max(xs)
        y_min_n, y_max_n = min(ys), max(ys)

        # Convert to pixels
        x_min = int(_clamp(x_min_n, 0.0, 1.0) * w)
        x_max = int(_clamp(x_max_n, 0.0, 1.0) * w)
        y_min = int(_clamp(y_min_n, 0.0, 1.0) * h)
        y_max = int(_clamp(y_max_n, 0.0, 1.0) * h)

        box_w = max(1, x_max - x_min)
        box_h = max(1, y_max - y_min)
        face_area = float(box_w * box_h)

        metrics.update({
            "face_box": [x_min, y_min, x_max, y_max],
            "face_box_w": box_w,
            "face_box_h": box_h,
            "face_area_frac": face_area / img_area,
        })

        # Center check
        face_cx = (x_min + x_max) / 2.0
        face_cy = (y_min + y_max) / 2.0
        img_cx = w / 2.0
        img_cy = h / 2.0
        center_dist = math.hypot(face_cx - img_cx, face_cy - img_cy)
        center_dist_frac = center_dist / min(w, h)

        metrics["center_offset_frac"] = center_dist_frac

        if center_dist_frac > self.cfg.max_center_offset_frac:
            reasons.append("FACE_NOT_CENTERED")

        # Size check
        area_frac = face_area / img_area
        if area_frac < self.cfg.min_face_area_frac:
            reasons.append("FACE_TOO_SMALL")
        if area_frac > self.cfg.max_face_area_frac:
            reasons.append("FACE_TOO_LARGE")

        # Pose check (yaw/pitch/roll)
        yaw = pitch = roll = None
        if result.facial_transformation_matrixes and len(result.facial_transformation_matrixes) > 0:
            mat = result.facial_transformation_matrixes[0]
            # mat is a NormalizedLandmarkList? In tasks it's a MatrixData with .data
            mat_data = getattr(mat, "data", None)
            if mat_data is not None and len(mat_data) == 16:
                yaw, pitch, roll = _get_pose_from_transform_matrix(list(mat_data))
                metrics["yaw_deg"] = yaw
                metrics["pitch_deg"] = pitch
                metrics["roll_deg"] = roll

                if abs(yaw) > self.cfg.max_abs_yaw:
                    reasons.append("POSE_YAW_TOO_LARGE")
                if abs(pitch) > self.cfg.max_abs_pitch:
                    reasons.append("POSE_PITCH_TOO_LARGE")
                if abs(roll) > self.cfg.max_abs_roll:
                    reasons.append("POSE_ROLL_TOO_LARGE")
            else:
                metrics["pose_note"] = "No 4x4 matrix data available"
        else:
            metrics["pose_note"] = "No facial_transformation_matrixes"

        ok = (len(reasons) == 0)
        return CheckResult(ok=ok, reasons=reasons, metrics=metrics)

    @staticmethod
    def draw_debug(image_bgr: np.ndarray, face_box: List[int], face_landmarks=None) -> np.ndarray:
        """Optional debug visualization."""
        out = image_bgr.copy()
        x1, y1, x2, y2 = face_box
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        return out


# -------------------------
# CLI usage
# -------------------------
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to input image (jpg/png)")
    parser.add_argument("--model", default="models/face_landmarker.task", help="Path to face_landmarker.task")
    parser.add_argument("--debug_out", default="", help="Optional path to save debug image")
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {args.image}")

    checker = IDPhotoChecker(model_path=args.model)
    res = checker.check(img)

    print("OK:", res.ok)
    print("Reasons:", res.reasons)
    print("Metrics:", res.metrics)

    if args.debug_out and "face_box" in res.metrics:
        dbg = checker.draw_debug(img, res.metrics["face_box"])
        cv2.imwrite(args.debug_out, dbg)
        print("Saved debug image to:", args.debug_out)


if __name__ == "__main__":
    main()

