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

    # Counters
    blink_count = 0                 # both eyes
    left_wink_count = 0            # left eye only
    right_wink_count = 0           # right eye only

    # Per-eye closed frame counters and state
    left_closed_frames = 0
    right_closed_frames = 0
    both_closed_frames = 0

    left_was_closed = False
    right_was_closed = False
    both_was_closed = False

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

            # Per-eye closed booleans
            left_closed = left_ear < EAR_THRESHOLD
            right_closed = right_ear < EAR_THRESHOLD
            both_closed = left_closed and right_closed

            # Handle both-eyes closed (blink) tracking first
            if both_closed:
                both_closed_frames += 1
            else:
                # rising edge for both eyes -> count blink (priority over winks)
                if both_was_closed and both_closed_frames >= CONSEC_FRAMES:
                    blink_count += 1
                both_closed_frames = 0

            # Left eye
            if left_closed:
                left_closed_frames += 1
            else:
                # left just reopened
                if left_was_closed and left_closed_frames >= CONSEC_FRAMES:
                    # only count a left-wink if it wasn't part of a both-eye blink
                    if not (both_was_closed and both_closed_frames >= CONSEC_FRAMES):
                        # ensure the other eye is open now (so single-eye event)
                        if not right_closed:
                            left_wink_count += 1
                left_closed_frames = 0

            # Right eye
            if right_closed:
                right_closed_frames += 1
            else:
                # right just reopened
                if right_was_closed and right_closed_frames >= CONSEC_FRAMES:
                    if not (both_was_closed and both_closed_frames >= CONSEC_FRAMES):
                        if not left_closed:
                            right_wink_count += 1
                right_closed_frames = 0

            # update previous-state flags
            left_was_closed = left_closed
            right_was_closed = right_closed
            both_was_closed = both_closed

        # --- HUD overlay ---
        h, w = frame.shape[:2]

        # semi-transparent dark panel at the top
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 100), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

        # Counters (left side)
        cv2.putText(frame, f"Blinks: {blink_count}",
                (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 120), 2)
        cv2.putText(frame, f"Left winks: {left_wink_count}",
                (16, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 0), 2)
        cv2.putText(frame, f"Right winks: {right_wink_count}",
                (16, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 180, 200), 2)

        if ear is not None:
            status_color = (0, 80, 255) if ear < EAR_THRESHOLD else (0, 255, 120)
            status_text  = "CLOSED" if ear < EAR_THRESHOLD else "open"
            cv2.putText(frame, f"EAR: {ear:.2f}  [{status_text}]",
                        (w - 300, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.72,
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
            blink_count = 0
            left_wink_count = 0
            right_wink_count = 0

            left_closed_frames = 0
            right_closed_frames = 0
            both_closed_frames = 0

            left_was_closed = False
            right_was_closed = False
            both_was_closed = False

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()
    print(f"Session ended. Total blinks: {blink_count}")


if __name__ == "__main__":
    main()
