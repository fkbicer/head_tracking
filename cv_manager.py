import cv2
from typing import Optional, Tuple

class CVManager:
    def __init__(self, cam_index: int = 0, width: Optional[int] = None, height: Optional[int] = None):
        self.cap = cv2.VideoCapture(cam_index)
        if not self.cap.isOpened():
            raise RuntimeError("Camera did not open.")
        if width:  self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height: self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    
    @staticmethod
    def bgr_to_rgb(frame: "cv2.Mat") -> "cv2.Mat":
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    @staticmethod
    def rgb_to_bgr(frame: "cv2.Mat") -> "cv2.Mat":
        return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    
    def show(self, win: str, frame: "cv2.Mat") -> None:
        cv2.imshow(win, frame)
    
    def release(self) -> None:
        self.cap.release()
        cv2.destroyAllWindows()