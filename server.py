
import os
import base64
import cv2
import numpy as np
import mediapipe as mp
import joblib

from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

MODEL_PATH = "models/isl_model.joblib"

# Load trained model and encoder
bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
encoder = bundle["encoder"]

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=2,
    min_detection_confidence=0.6
)


def extract_features(results):
    slots = {"Left": None, "Right": None}

    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_lms, handed in zip(
            results.multi_hand_landmarks,
            results.multi_handedness
        ):
            side = handed.classification[0].label

            pts = np.array(
                [[p.x, p.y, p.z] for p in hand_lms.landmark],
                dtype=np.float32
            )

            pts -= pts[0]
            scale = np.max(np.linalg.norm(pts[:, :2], axis=1))

            if scale > 1e-6:
                pts /= scale

            slots[side] = pts.flatten()

    zero = np.zeros(63, dtype=np.float32)

    return np.concatenate([
        slots["Left"] if slots["Left"] is not None else zero,
        slots["Right"] if slots["Right"] is not None else zero
    ])


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True) or {}
        image_data = data.get("image", "")

        if not image_data:
            return jsonify({"error": "No image received"}), 400

        if "," in image_data:
            image_data = image_data.split(",", 1)[1]

        image_bytes = base64.b64decode(image_data)
        image_array = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({"error": "Invalid image"}), 400

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if not results.multi_hand_landmarks:
            return jsonify({
                "hand_detected": False,
                "prediction": None,
                "confidence": 0
            })

        features = extract_features(results)
        probabilities = model.predict_proba([features])[0]

        best_index = int(np.argmax(probabilities))
        encoded_class = model.classes_[best_index]
        label = encoder.inverse_transform([encoded_class])[0]

        confidence = float(probabilities[best_index])
        prediction = label if confidence >= 0.75 else "Unknown"

        return jsonify({
            "hand_detected": True,
            "prediction": prediction,
            "confidence": round(confidence * 100, 2)
        })

    except Exception as error:
        return jsonify({"error": str(error)}), 500


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5001)),
        debug=False
    )

