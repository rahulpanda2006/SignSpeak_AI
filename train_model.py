import os
import csv
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

CSV_PATH = os.path.join("dataset", "landmarks.csv")
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

def main():
    if not os.path.exists(CSV_PATH):
        raise SystemExit("No dataset found. Run: python collect_data.py")
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if len(rows) < 3:
        raise SystemExit("Collect samples for at least two classes first.")
    data = rows[1:]
    labels = np.array([r[0] for r in data])
    X = np.array([[float(v) for v in r[1:]] for r in data], dtype=np.float32)

    unique, counts = np.unique(labels, return_counts=True)
    print("Samples per class:", dict(zip(unique, counts)))
    if len(unique) < 2:
        raise SystemExit("At least two different labels are required.")
    if counts.min() < 5:
        raise SystemExit("Collect at least 5 samples per class; 50-100+ is recommended.")

    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu",
                      max_iter=600, early_stopping=True, random_state=42)
    )
    print("Training model...")
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(f"\nHold-out accuracy: {accuracy_score(y_test, pred):.3f}")
    print(classification_report(y_test, pred, target_names=encoder.classes_,
                                zero_division=0))
    joblib.dump({"model": model, "encoder": encoder}, os.path.join(MODEL_DIR, "isl_model.joblib"))
    print("Saved: models/isl_model.joblib")
    print("Keep a separate test set from different recording sessions for a more reliable evaluation.")

if __name__ == "__main__":
    main()
