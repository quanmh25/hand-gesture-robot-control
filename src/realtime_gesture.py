
from pathlib import Path
import sys
import time

import cv2
import mediapipe as mp
import numpy as np
import joblib

import socket



# Add the project root to the Python module search path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import extract_features


# Paths to the models
MODEL_PATH = ROOT / "models" / "hand_landmarker.task"
CLASSIFIER_PATH = ROOT / "models" / "best_model.joblib"


# Real-time recognition settings
CONFIDENCE_THRESHOLD = 0.90
STABLE_FRAMES = 5

# UDP communication settings
UDP_IP = "127.0.0.1"
UDP_PORT = 47832

# Create a UDP socket
udp_socket = socket.socket(
    socket.AF_INET,
    socket.SOCK_DGRAM
)

# Map gestures to robot commands
GESTURE_COMMANDS = {
    "like": "forward",
    "dislike": "reverse",
    "one": "left",
    "peace": "right",
    "stop": "stop"
}


# Connections between hand landmarks
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


# Load the trained gesture classifier
classifier = joblib.load(CLASSIFIER_PATH)


# Configure the hand landmarker
options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=1
)


# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")


# Timestamp variables
start_time = time.monotonic()
last_timestamp = -1


# Prediction smoothing variables
previous_gesture = None
gesture_count = 0
stable_gesture = "stop"


# FPS measurement variables
fps = 0.0
frame_count = 0
fps_start_time = time.perf_counter()


try:
    with mp.tasks.vision.HandLandmarker.create_from_options(
        options
    ) as landmarker:

        while True:

            # Capture a frame
            ret, frame = cap.read()

            if not ret:
                break

            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            # Create a MediaPipe image
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # Generate a strictly increasing timestamp
            timestamp = int(
                (time.monotonic() - start_time) * 1000
            )

            timestamp = max(timestamp, last_timestamp + 1)
            last_timestamp = timestamp

            # Detect hand landmarks
            result = landmarker.detect_for_video(
                mp_image, timestamp
            )

            height, width = frame.shape[:2]

            # Default prediction
            gesture = "No hand"
            confidence = 0.0

            if result.hand_landmarks:

                hand = result.hand_landmarks[0]

                # Extract 21 pairs of x/y coordinates
                landmarks = np.array(
                    [[lm.x, lm.y] for lm in hand],
                    dtype=np.float32
                )

                # Convert (21, 2) to (1, 42)
                X = landmarks.reshape(1, 42)

                # Apply the same preprocessing used in training
                X_features = extract_features(
                    X, engineered=False
                )

                # Predict class probabilities
                probabilities = classifier.predict_proba(
                    X_features
                )[0]

                # Select the most probable gesture
                class_index = np.argmax(probabilities)

                gesture = classifier.classes_[class_index]
                confidence = probabilities[class_index]


            # Confidence filtering and prediction smoothing
            if (
                not result.hand_landmarks
                or confidence < CONFIDENCE_THRESHOLD
            ):

                # Stop immediately when prediction is unreliable
                stable_gesture = "stop"
                previous_gesture = None
                gesture_count = 0

            elif gesture == "stop":

                # Accept the stop gesture immediately
                stable_gesture = "stop"
                previous_gesture = None
                gesture_count = 0

            else:

                # Count consecutive identical predictions
                if gesture == previous_gesture:
                    gesture_count += 1
                else:
                    previous_gesture = gesture
                    gesture_count = 1

                # Accept a gesture only after enough frames
                if gesture_count >= STABLE_FRAMES:
                    stable_gesture = gesture
                else:
                    stable_gesture = "stop"


            # Convert the stable gesture into a robot command
            command = GESTURE_COMMANDS.get(
                stable_gesture, "stop"
            )

            # Send the command to Webots
            udp_socket.sendto(
                command.encode("utf-8"),
                (UDP_IP, UDP_PORT)
            )

            # Draw hand skeleton and landmarks
            for hand in result.hand_landmarks:

                points = [
                    (int(lm.x * width), int(lm.y * height))
                    for lm in hand
                ]

                # Draw connections
                for start, end in HAND_CONNECTIONS:
                    cv2.line(
                        frame,
                        points[start],
                        points[end],
                        (255, 255, 255),
                        2
                    )

                # Draw landmark points
                for point in points:
                    cv2.circle(
                        frame,
                        point,
                        4,
                        (0, 255, 0),
                        -1
                    )


            # Calculate average FPS over one second
            frame_count += 1

            elapsed_time = (
                time.perf_counter() - fps_start_time
            )

            if elapsed_time >= 1.0:

                fps = frame_count / elapsed_time

                frame_count = 0
                fps_start_time = time.perf_counter()


            # Display raw prediction and confidence
            cv2.putText(
                frame,
                f"Prediction: {gesture} ({confidence:.1%})",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # Select command display color
            if stable_gesture == "stop":
                command_color = (0, 0, 255)
            else:
                command_color = (0, 255, 0)

            # Display the accepted gesture
            cv2.putText(
                frame,
                f"Command: {command.upper()}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                command_color,
                2
            )

            # Display FPS
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            # Display consecutive prediction count
            cv2.putText(
                frame,
                f"Stable frames: "
                f"{min(gesture_count, STABLE_FRAMES)}/{STABLE_FRAMES}",
                (20, 140),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.imshow("Real-time Gesture Recognition", frame)

            # Press Q to exit
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:
    try:
        # Send a stop command before exiting
        udp_socket.sendto(
            b"stop",
            (UDP_IP, UDP_PORT)
        )
    finally:
        udp_socket.close()
        cap.release()
        cv2.destroyAllWindows()
