
import os
import csv
import base64
import cv2
import numpy as np
import mediapipe as mp

from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

DATASET = "dataset/landmarks.csv"

# Load collected A-sign samples
samples = []

if os.path.exists(DATASET):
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
    raise RuntimeError("At least 2 A samples are required.")

samples = np.array(samples)

# Calculate similarity threshold
distances = []

for i in range(len(samples)):
    others = np.delete(samples, i, axis=0)
    nearest = np.min(
        np.linalg.norm(others - samples[i], axis=1)
    )
    distances.append(nearest)

threshold = max(float(np.percentile(distances, 95)) * 1.5, 0.5)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=0,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        if not data or "image" not in data:
            return jsonify({"error": "No image received"}), 400

        image_data = data["image"].split(",", 1)[-1]
        image_bytes = base64.b64decode(image_data)

        image_array = np.frombuffer(
            image_bytes, dtype=np.uint8
        )

        frame = cv2.imdecode(
            image_array, cv2.IMREAD_COLOR
        )

        if frame is None:
            return jsonify({"error": "Invalid image"}), 400

        frame = cv2.flip(frame, 1)

        frame = cv2.resize(frame, (160, 120))
        print("BEFORE MEDIAPIPE", flush=True)
        results = hands.process(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        )

        print("AFTER MEDIAPIPE", flush=True)
        if not results.multi_hand_landmarks:
            return jsonify({
                "label": "No Hand",
                "similarity": 0
            })

        hand = results.multi_hand_landmarks[0]
        points = np.array(
            [[p.x, p.y, p.z] for p in hand.landmark],
            dtype=np.float32
        )

        points -= points[0]

        scale = np.max(
            np.linalg.norm(points[:, :2], axis=1)
        )

        if scale <= 1e-6:
            return jsonify({
                "label": "Unknown Sign",
                "similarity": 0
            })

        points /= scale
        feature = points.flatten()

        distances = np.linalg.norm(
            samples - feature, axis=1
        )

        nearest = float(np.min(distances))

        if nearest <= threshold:
            similarity = max(
                0.0, 1.0 - nearest / threshold
            ) * 100

            label = "A SIGN DETECTED"
        else:
            similarity = 0
            label = "Unknown Sign"

        return jsonify({
            "label": label,
            "similarity": round(similarity, 1)
        })

    except Exception as error:
        return jsonify({"error": str(error)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5001)), debug=False)
