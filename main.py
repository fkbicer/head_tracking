import cv2
import numpy as np
import mediapipe as mp
import win32api

mp_drawing = mp.solutions.drawing_utils
mp_styles   = mp.solutions.drawing_styles
mp_mesh     = mp.solutions.face_mesh
SCREEN_W = win32api.GetSystemMetrics(0)
SCREEN_H = win32api.GetSystemMetrics(1)
def average_landmarks(multi_face_landmarks):
    """
    multi_face_landmarks listesindeki tüm landmark'ların x, y, z ortalamasını döndürür.
    Dönüş: (avg_x, avg_y, avg_z)
    """
    total_x = total_y = total_z = 0.0
    count = 0

    for face in multi_face_landmarks:
        for lm in face.landmark:
            total_x += lm.x
            total_y += lm.y
            total_z += lm.z
            count += 1

    if count == 0:
        return None  # landmark yoksa

    return total_x / count, total_y / count, total_z / count

def draw_average_point(frame, avg_xyz, image_size, color=(0, 0, 255), radius=5):
    """
    Ortalama (x,y,z) normalize değerini piksel koordinatına çevirip ekranda çizer.
    image_size: (height, width)
    color: BGR renk
    """
    avg_x, avg_y, _ = avg_xyz
    h, w = image_size
    px = int(avg_x * w)
    py = int(avg_y * h)
    cv2.circle(frame, (px, py), radius, color, -1)  # -1 => dolu daire

def move_mouse_by_delta(delta_x, delta_y, threshold=10, dominance_ratio=2):
    """
    delta_x, delta_y: piksel farkları
    threshold: min hareket eşiği
    dominance_ratio: bir eksenin diğerinden ne kadar büyük olursa baskın sayılacak (örn. 1.5 => %50 daha büyük)
    """
    # Dead zone
    if abs(delta_x) < threshold:
        delta_x = 0
    if abs(delta_y) < threshold:
        delta_y = 0

    # Baskın eksen mantığı
    if delta_x != 0 and delta_y != 0:
        if abs(delta_x) > abs(delta_y) * dominance_ratio:
            delta_y = 0  # sadece yatay
        elif abs(delta_y) > abs(delta_x) * dominance_ratio:
            delta_x = 0  # sadece dikey

    # Hiç hareket yoksa çık
    if delta_x == 0 and delta_y == 0:
        return

    curr_x, curr_y = win32api.GetCursorPos()
    new_x = max(0, min(SCREEN_W - 1, curr_x + int(delta_x)))
    new_y = max(0, min(SCREEN_H - 1, curr_y + int(delta_y)))
    win32api.SetCursorPos((new_x, new_y))



def main():
    prev_avg = None
    cap = cv2.VideoCapture(0)  # Windows'ta sorun olursa: cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError("Kamera açılamadı.")

    # Ayarlar:
    # static_image_mode=False => video için daha hızlı (tracking kullanır)
    # max_num_faces=1 => tek yüz bekliyorsan 1 iyidir
    # refine_landmarks=True => iris noktalarını da ekler (toplam 478 landmark)
    SHOW_INDEX = False  # Landmark index'lerini yazmak için True yap
    with mp_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,      # iris için
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh:

        while True:
            frame_count = 0

            ok, frame = cap.read()
            if not ok:
                break

            # MediaPipe RGB ister
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = face_mesh.process(rgb)
            rgb.flags.writeable = True

            if results.multi_face_landmarks:
                h, w = frame.shape[:2]
                for face_landmarks in results.multi_face_landmarks:
                    # 1) Hazır stillerle mesh + kontur + iris çiz
                    mp_drawing.draw_landmarks(
                        image=frame,
                        landmark_list=face_landmarks,
                        connections=mp_mesh.FACEMESH_TESSELATION,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=mp_styles.get_default_face_mesh_tesselation_style()
                    )

            avg_xyz = average_landmarks(results.multi_face_landmarks)
            draw_average_point(frame, avg_xyz, frame.shape[:2])
            
            if avg_xyz:
                if prev_avg:
                    dx_norm = avg_xyz[0]- prev_avg[0]
                    dy_norm = avg_xyz[1]- prev_avg[1]

                    dx_pix = -dx_norm * SCREEN_W * 8
                    dy_pix = dy_norm * SCREEN_H * 10

                    if frame_count % 10 == 0:
                        move_mouse_by_delta(dx_pix, dy_pix)
                    
                
                prev_avg = avg_xyz
            
            frame_count += 1
            cv2.imshow("MediaPipe Face Mesh (q: çıkış)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
