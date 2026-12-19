import os
import time
import cv2
import joblib
import numpy as np
import mediapipe as mp
import pyttsx3
import threading

MODEL_PATH = os.path.join("models", "isl_model.joblib")
if not os.path.exists(MODEL_PATH):
    raise SystemExit("Model missing. First run collect_data.py and train_model.py.")
bundle = joblib.load(MODEL_PATH)
model, encoder = bundle["model"], bundle["encoder"]

mp_hands = mp.solutions.hands
drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2,
                       min_detection_confidence=0.6, min_tracking_confidence=0.6)

def extract_features(results):
    slots = {"Left": None, "Right": None}
    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_lms, handed in zip(results.multi_hand_landmarks, results.multi_handedness):
            side = handed.classification[0].label
            pts = np.array([[p.x, p.y, p.z] for p in hand_lms.landmark], dtype=np.float32)
            pts -= pts[0]
            scale = np.max(np.linalg.norm(pts[:, :2], axis=1))
            if scale > 1e-6:
                pts /= scale
            slots[side] = pts.flatten()
    zero = np.zeros(63, dtype=np.float32)
    return np.concatenate([slots["Left"] if slots["Left"] is not None else zero,
                           slots["Right"] if slots["Right"] is not None else zero])

def speak(text):
    def worker():
        try:
            engine = pyttsx3.init()
            engine.say(text)
            engine.runAndWait()
            engine.stop()
        except Exception as e:
            print("Speech error:", e)
    threading.Thread(target=worker, daemon=True).start()

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Cannot open webcam. Check camera permissions.")
    sentence = ""
    current_label, confidence = "No sign", 0.0
    candidate, stable_frames, last_added = "", 0, 0.0
    print("Controls: hold a sign steady to add it | SPACE=speak | C=clear | B=backspace | Q=quit")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if results.multi_hand_landmarks:
            for hand_lms in results.multi_hand_landmarks:
                drawing.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)
            features = extract_features(results).reshape(1, -1)
            probs = model.predict_proba(features)[0]
            idx = int(np.argmax(probs))
            confidence = float(probs[idx])
            current_label = str(encoder.inverse_transform([idx])[0])
            if confidence >= 0.75:
                if current_label == candidate:
                    stable_frames += 1
                else:
                    candidate, stable_frames = current_label, 1
                # Add a sign only after it is stable; cooldown avoids repeated letters.
                if stable_frames >= 12 and time.time() - last_added > 1.0:
                    token = current_label.upper()
                    if token == "SPACE":
                        sentence += " "
                    elif token == "DELETE":
                        sentence = sentence[:-1]
                    elif len(token) == 1:
                        sentence += token
                    else:
                        sentence += (" " if sentence and not sentence.endswith(" ") else "") + token + " "
                    last_added = time.time()
                    stable_frames = 0
            else:
                candidate, stable_frames = "", 0
        else:
            current_label, confidence = "No hand", 0.0
            candidate, stable_frames = "", 0

        cv2.rectangle(frame, (0, 0), (frame.shape[1], 115), (25, 25, 25), -1)
        cv2.putText(frame, f"Prediction: {current_label}  ({confidence*100:.1f}%)",
                    (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 180), 2)
        cv2.putText(frame, f"Sentence: {sentence[-55:]}",
                    (15, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(frame, "SPACE Speak | C Clear | B Backspace | Q Quit",
                    (15, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1)
        cv2.imshow("SignSpeak AI - ISL Translator", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == 32:
            if sentence.strip():
                speak(sentence.strip())
        elif key == ord("c"):
            sentence = ""
        elif key == ord("b"):
            sentence = sentence[:-1]

    cap.release()
    cv2.destroyAllWindows()
    hands.close()

if __name__ == "__main__":
    main()
