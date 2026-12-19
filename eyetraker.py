import cv2
import mediapipe as mp
import numpy as np
import time
import winsound  # Built-in Windows library for sound

# Thresholds
EAR_THRESHOLD = 0.22  # Below this means eyes are closed
CONSEC_SEC = 1.5      # Time in seconds to trigger alert

# Specific eye landmark indices for the new landmark model
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

def eye_aspect_ratio(landmarks, eye_indices):
    pts = [np.array([landmarks[i].x, landmarks[i].y]) for i in eye_indices]
    A = np.linalg.norm(pts[1] - pts[5])
    B = np.linalg.norm(pts[2] - pts[4])
    C = np.linalg.norm(pts[0] - pts[3])




    
    return (A + B) / (2.0 * C)

# Setup MediaPipe Options
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='face_landmarker.task'),
    running_mode=VisionRunningMode.VIDEO
)

cap = cv2.VideoCapture(0)
closed_start_time = None

with FaceLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        timestamp_ms = int(time.time() * 1000)
        
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        if result.face_landmarks:
            landmarks = result.face_landmarks[0]
            left_ear = eye_aspect_ratio(landmarks, LEFT_EYE)
            right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE)
            ear = (left_ear + right_ear) / 2.0

            if ear < EAR_THRESHOLD:
                if closed_start_time is None:
                    closed_start_time = time.time()
                
                if time.time() - closed_start_time >= CONSEC_SEC:
                    cv2.putText(frame, "ALERT: ASLEEP!", (30, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                    
                    # Play Windows Beep: (Frequency in Hz, Duration in ms)
                    # SND_ASYNC stops the window frame from freezing while sound plays
                    winsound.Beep(2000, 200) 
            else:
                closed_start_time = None
                cv2.putText(frame, "Eyes Open", (30, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow('Sleep Detector', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()






