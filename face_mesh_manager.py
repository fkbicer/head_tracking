# face_mesh_engine.py
import numpy as np
import mediapipe as mp
from typing import Optional, List

__mp_mesh     = mp.solutions.face_mesh
__mp_drawing = mp.solutions.drawing_utils

class FaceMeshEngine:
    def __init__(
        self,
        static_image_mode: bool = False,
        max_num_faces: int = 1,
        refine_landmarks: bool = True,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        self.mesh = __mp_mesh.FaceMesh(
            static_image_mode=static_image_mode,
            max_num_faces=max_num_faces,
            refine_landmarks=refine_landmarks,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def process_rgb(self, rgb_frame):
        res = self.mesh.process(rgb_frame)
        out = []
        if not res.multi_face_landmarks:
            return out

        h, w = rgb_frame.shape[:2]
        for face_landmarks in res.multi_face_landmarks:
            pts = np.array([(int(lm.x * w), int(lm.y * h)) for lm in face_landmarks.landmark], dtype=np.int32)
            out.append(pts_px=pts, image_size=(h, w))
        return out

    def close(self):
        self.mesh.close()
