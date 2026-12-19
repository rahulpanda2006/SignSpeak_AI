import csv
import os
import cv2
import mediapipe as mp
import numpy as np

OUT = os.path.join("dataset", "landmarks.csv")
os.makedirs("dataset", exist_ok=True)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False, max_num_hands=2,
    min_detection_confidence=0.6, min_tracking_confidence=0.6
)
drawing = mp.solutions.drawing_utils

def extract_features(results):
    """Return 126 normalized values: 2 hands x 21 landmarks x (x,y,z)."""
    slots = {"Left": None, "Right": None}
    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_lms, handed in zip(results.multi_hand_landmarks, results.multi_handedness):
            side = handed.classification[0].label
            pts = np.array([[p.x, p.y, p.z] for p in hand_lms.landmark], dtype=np.float32)
            pts -= pts[0]  # wrist-relative coordinates
            scale = np.max(np.linalg.norm(pts[:, :2], axis=1))
            if scale > 1e-6:
                pts /= scale
            slots[side] = pts.flatten()
    zero = np.zeros(63, dtype=np.float32)
    return np.concatenate([slots["Left"] if slots["Left"] is not None else zero,
                           slots["Right"] if slots["Right"] is not None else zero])

def main():
    label = input("Enter the sign label (A-Z or a word such as HELLO): ").strip().upper()
    if not label or "," in label:
        print("Invalid label.")
        return
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam. Check camera permissions.")
        return

    new_file = not os.path.exists(OUT)
    count = 0
    print(f"\nCollecting class: {label}")
    print("Show the sign. Press SPACE to save a sample, Q to quit.")
    with open(OUT, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["label"] + [f"f{i}" for i in range(126)])
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)
            if results.multi_hand_landmarks:
                for hand_lms in results.multi_hand_landmarks:
                    drawing.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)
            cv2.putText(frame, f"Label: {label} | Saved: {count}", (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
            cv2.putText(frame, "SPACE = save sample | Q = quit", (15, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            cv2.imshow("SignSpeak - Data Collection", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == 32:
                if not results.multi_hand_landmarks:
                    print("No hand detected; sample skipped.")
                    continue
                writer.writerow([label] + extract_features(results).tolist())
                count += 1
                print(f"Saved {count}")
    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print(f"Finished. Added {count} samples for {label}.")

if __name__ == "__main__":
    main()
