"""
Blink Counter - detects and counts eye blinks via webcam.

Requirements:
    pip install opencv-python mediapipe

Controls:
    q or ESC  - quit
    r         - reset blink count
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import math
from pathlib import Path
import time
import urllib.request

# --- Eye landmark indices for MediaPipe Face Mesh ---
# Each tuple: (p1, p2, p3, p4, p5, p6) following the EAR formula
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]

EAR_THRESHOLD = 0.22   # below this → eye is closed
CONSEC_FRAMES  = 2     # frames eye must be closed to register a blink
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


def euclidean(p1, p2):
    return math.hypot(p1.x - p2.x, p1.y - p2.y)


def eye_aspect_ratio(landmarks, eye_indices):
    """
    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    Drops sharply when the eye closes.
    """
    pts = [landmarks[i] for i in eye_indices]
    # vertical distances
    v1 = euclidean(pts[1], pts[5])
    v2 = euclidean(pts[2], pts[4])
    # horizontal distance
    h  = euclidean(pts[0], pts[3])
    return (v1 + v2) / (2.0 * h + 1e-6)


def ensure_model_path():
    model_path = Path(__file__).with_name("face_landmarker.task")
    if not model_path.exists():
        print("Downloading face_landmarker.task...")
        urllib.request.urlretrieve(MODEL_URL, model_path)
    return str(model_path)


def main():
    model_path = ensure_model_path()
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = vision.FaceLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: could not open webcam.")
        return

    blink_count    = 0
    closed_frames  = 0
    eye_was_closed = False

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect_for_video(mp_image, int(time.time() * 1000))

        ear = None

        if result.face_landmarks:
            landmarks = result.face_landmarks[0]

            left_ear  = eye_aspect_ratio(landmarks, LEFT_EYE)
            right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE)
            ear       = (left_ear + right_ear) / 2.0

            eye_closed = ear < EAR_THRESHOLD

            if eye_closed:
                closed_frames += 1
            else:
                # rising edge: eyes just reopened after being closed long enough
                if eye_was_closed and closed_frames >= CONSEC_FRAMES:
                    blink_count += 1
                closed_frames = 0

            eye_was_closed = eye_closed

        # --- HUD overlay ---
        h, w = frame.shape[:2]

        # semi-transparent dark panel at the top
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 70), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

        cv2.putText(frame, f"Blinks: {blink_count}",
                    (16, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 120), 2)

        if ear is not None:
            status_color = (0, 80, 255) if ear < EAR_THRESHOLD else (0, 255, 120)
            status_text  = "CLOSED" if ear < EAR_THRESHOLD else "open"
            cv2.putText(frame, f"EAR: {ear:.2f}  [{status_text}]",
                        (w - 270, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.72,
                        status_color, 2)
        else:
            cv2.putText(frame, "No face detected",
                        (w - 270, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.72,
                        (0, 165, 255), 2)

        cv2.putText(frame, "q/ESC: quit   r: reset",
                    (16, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (180, 180, 180), 1)

        cv2.imshow("Blink Counter", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):   # q or ESC
            break
        if key == ord('r'):
            blink_count   = 0
            closed_frames = 0

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()
    print(f"Session ended. Total blinks: {blink_count}")


if __name__ == "__main__":
    main()
