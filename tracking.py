"""Local video-only lip tracking. Inputs are unmirrored OpenCV camera frames."""
from hashlib import sha256
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
MODEL = Path(__file__).resolve().parent / "weights/face_landmarker.task"
MODEL_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"


class MouthTracker:
    def __init__(self):
        data = MODEL.read_bytes()
        if sha256(data).hexdigest() != MODEL_SHA256:
            raise ValueError("입술 추적 모델 파일의 SHA-256이 일치하지 않습니다.")
        vision = mp.tasks.vision
        options = vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=data),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=2,  # Reject multi-person frames instead of selecting a bystander.
        )
        self._detector = vision.FaceLandmarker.create_from_options(options)
        self._last_ms = -1
        self._box = None

    def close(self):
        if self._detector is not None:
            self._detector.close()
            self._detector = None

    def _reject(self, status):
        self._box = None
        return None, None, status

    def track(self, bgr, timestamp_ms):
        """Return (RGB crop, source xywh, status). On rejection both data fields are None."""
        if self._detector is None:
            raise RuntimeError("입술 추적기가 종료되었습니다.")
        if (not isinstance(bgr, np.ndarray) or bgr.dtype != np.uint8 or
                bgr.ndim != 3 or bgr.shape[2] != 3 or min(bgr.shape[:2]) < 64):
            return self._reject("카메라 영상을 확인하세요")
        h, w = bgr.shape[:2]
        # Only the detector sees a reduced copy. Crop from the original resolution.
        view = cv2.resize(bgr, (640, round(h * 640 / w))) if w > 640 else bgr
        image = mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=cv2.cvtColor(view, cv2.COLOR_BGR2RGB))
        now = max(self._last_ms + 1, int(timestamp_ms))
        gap = now - self._last_ms
        self._last_ms = now
        faces = self._detector.detect_for_video(image, now).face_landmarks
        if not faces:
            return self._reject("얼굴을 화면 중앙에 맞춰 주세요")
        if len(faces) != 1:
            return self._reject("한 사람만 화면에 나오도록 해 주세요")

        points = np.array([(faces[0][i].x * w, faces[0][i].y * h)
                           for i in (33, 263, 1, 61, 291, 0, 17)])
        if not np.isfinite(points).all():
            return self._reject("얼굴을 화면 중앙에 맞춰 주세요")
        left, right, nose, corner_l, corner_r, top, bottom = points
        eye_line = right - left
        span = np.linalg.norm(eye_line)
        if span < 60:
            return self._reject("카메라에 조금 더 가까이 오세요")
        yaw = np.dot(nose - (left + right) / 2, eye_line) / span**2
        if abs(yaw) > 0.22 or abs(eye_line[1]) > span * 0.26:
            return self._reject("고개를 바로 세우고 정면을 봐 주세요")

        # Anchor scale to the eyes so opening the mouth doesn't zoom the crop.
        center = (corner_l + corner_r + top + bottom) / 4
        size = max(span * 0.94, np.linalg.norm(corner_r - corner_l) * 1.45)
        box = np.array([*center, size])
        if self._box is not None and gap < 200:
            if np.linalg.norm(center - self._box[:2]) < size * 0.15:
                box = self._box + (box - self._box) * [0.55, 0.55, 0.2]
        x, y = np.rint(box[:2] - box[2] / 2).astype(int).tolist()
        side = round(float(box[2]))
        if x < 0 or y < 0 or x + side > w or y + side > h:
            return self._reject("입술이 화면 안에 들어오도록 해 주세요")
        self._box = box
        crop = cv2.resize(bgr[y:y+side, x:x+side], (96, 96), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), (x, y, side, side), "입술 추적 중"
