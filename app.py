
import cv2
import csv
import numpy as np
import mediapipe as mp
import os

DATASET = "dataset/landmarks.csv"

if not os.path.exists(DATASET):
    raise SystemExit("Dataset not found!")

samples = []

with open(DATASET, newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        if row["label"].upper() == "A":
            features = np.array(
                [float(row[f"f{i}"]) for i in range(63)],
                dtype=np.float32
            )
            samples.append(features)

if len(samples) < 2:
    raise SystemExit("At least 2 A samples are required.")

samples = np.array(samples)

# Calculate a rough similarity threshold from the collected samples
distances = []

for i in range(len(samples)):
    others = np.delete(samples, i, axis=0)
    nearest = np.min(np.linalg.norm(others - samples[i], axis=1))
    distances.append(nearest)

threshold = max(np.percentile(distances, 95) * 1.5, 0.5)

mp_hands = mp.solutions.hands
drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise SystemExit("Cannot open webcam. Check camera permission.")

print("SignSpeak AI - A Sign Detection Started")
print("Press Q to quit.")

while True:
    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)
    results = hands.process(
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    )

    prediction = "No Hand"
    confidence = 0.0

    if results.multi_hand_landmarks:
        for hand, handedness in zip(
            results.multi_hand_landmarks,
            results.multi_handedness
        ):
            drawing.draw_landmarks(
                frame, hand, mp_hands.HAND_CONNECTIONS
            )

            side = handedness.classification[0].label

            if side != "Left":
                prediction = "Show LEFT hand"
                continue

            points = np.array(
                [[p.x, p.y, p.z] for p in hand.landmark],
                dtype=np.float32
            )

            points -= points[0]
            scale = np.max(
                np.linalg.norm(points[:, :2], axis=1)
            )

            if scale > 1e-6:
                points /= scale

            feature = points.flatten()

            distances = np.linalg.norm(
                samples - feature, axis=1
            )

            nearest = float(np.min(distances))

            if nearest <= threshold:
                prediction = "A SIGN DETECTED"
                confidence = max(
                    0.0, 1.0 - nearest / threshold
                ) * 100
            else:
                prediction = "Unknown Sign"

    cv2.rectangle(
        frame, (0, 0), (frame.shape[1], 90),
        (25, 25, 25), -1
    )

    cv2.putText(
        frame, prediction, (15, 38),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
        (0, 255, 100), 2
    )

    cv2.putText(
        frame, f"Similarity: {confidence:.1f}%",
        (15, 72), cv2.FONT_HERSHEY_SIMPLEX,
        0.6, (255, 255, 255), 2
    )

    cv2.imshow("SignSpeak AI - A Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()
