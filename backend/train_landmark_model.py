import os
import numpy as np
import joblib
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def generate_synthetic_data(samples_per_class=1500):
    """
    Generate synthetic landmark ratio vectors for 7 emotions:
    0: mouth_width, 1: mouth_height, 2: eyebrow_distance,
    3: eyebrow_eye_left, 4: eyebrow_eye_right, 
    5: mouth_nose_left, 6: mouth_nose_right,
    7: lip_chin, 8: forehead_eyebrow,
    9: eye_mouth_left, 10: eye_mouth_right
    """
    emotions = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
    X = []
    y = []

    np.random.seed(42)

    # Standard feature profiles: (mean, standard_deviation)
    # The indexes map to the 11 geometric ratios extracted from FaceMesh
    profiles = {
        "Angry": [
            (0.38, 0.02), # mouth_width
            (0.14, 0.02), # mouth_height
            (0.18, 0.02), # eyebrow_distance (furrowed, close together)
            (0.13, 0.015),# eyebrow_eye_left (pulled down)
            (0.13, 0.015),# eyebrow_eye_right
            (0.42, 0.02), # mouth_nose_left
            (0.42, 0.02), # mouth_nose_right
            (0.35, 0.02), # lip_chin
            (0.24, 0.02), # forehead_eyebrow
            (0.36, 0.02), # eye_mouth_left
            (0.36, 0.02), # eye_mouth_right
        ],
        "Disgust": [
            (0.35, 0.02), # mouth_width (narrowed lips)
            (0.15, 0.02), # mouth_height
            (0.21, 0.02), # eyebrow_distance
            (0.14, 0.015),# eyebrow_eye_left
            (0.14, 0.015),# eyebrow_eye_right
            (0.35, 0.02), # mouth_nose_left (wrinkled nose, pulled up)
            (0.35, 0.02), # mouth_nose_right
            (0.34, 0.02), # lip_chin
            (0.23, 0.02), # forehead_eyebrow
            (0.32, 0.02), # eye_mouth_left
            (0.32, 0.02), # eye_mouth_right
        ],
        "Fear": [
            (0.42, 0.03), # mouth_width
            (0.28, 0.04), # mouth_height (partially open mouth)
            (0.25, 0.02), # eyebrow_distance (pulled in but raised)
            (0.23, 0.02), # eyebrow_eye_left (raised)
            (0.23, 0.02), # eyebrow_eye_right
            (0.44, 0.02), # mouth_nose_left
            (0.44, 0.02), # mouth_nose_right
            (0.39, 0.03), # lip_chin
            (0.17, 0.02), # forehead_eyebrow
            (0.44, 0.03), # eye_mouth_left
            (0.44, 0.03), # eye_mouth_right
        ],
        "Happy": [
            (0.53, 0.03), # mouth_width (smiling wide)
            (0.18, 0.02), # mouth_height (corners pulled wide)
            (0.28, 0.02), # eyebrow_distance
            (0.19, 0.015),# eyebrow_eye_left
            (0.19, 0.015),# eyebrow_eye_right
            (0.38, 0.02), # mouth_nose_left (pulled up/out)
            (0.38, 0.02), # mouth_nose_right
            (0.33, 0.02), # lip_chin
            (0.21, 0.02), # forehead_eyebrow
            (0.32, 0.02), # eye_mouth_left (shorter distance due to smile)
            (0.32, 0.02), # eye_mouth_right
        ],
        "Sad": [
            (0.35, 0.02), # mouth_width (pursed/small)
            (0.12, 0.02), # mouth_height
            (0.23, 0.02), # eyebrow_distance
            (0.24, 0.02), # eyebrow_eye_left (inner brows raised)
            (0.24, 0.02), # eyebrow_eye_right
            (0.46, 0.02), # mouth_nose_left
            (0.46, 0.02), # mouth_nose_right
            (0.30, 0.02), # lip_chin (corners pulled down)
            (0.16, 0.02), # forehead_eyebrow
            (0.39, 0.02), # eye_mouth_left
            (0.39, 0.02), # eye_mouth_right
        ],
        "Surprise": [
            (0.38, 0.03), # mouth_width (narrowed, oval)
            (0.48, 0.05), # mouth_height (jaw dropped very low)
            (0.34, 0.03), # eyebrow_distance (eyebrows arched wide)
            (0.28, 0.02), # eyebrow_eye_left (raised very high)
            (0.28, 0.02), # eyebrow_eye_right
            (0.50, 0.03), # mouth_nose_left
            (0.50, 0.03), # mouth_nose_right
            (0.48, 0.04), # lip_chin
            (0.13, 0.02), # forehead_eyebrow
            (0.52, 0.04), # eye_mouth_left (long distance due to jaw drop)
            (0.52, 0.04), # eye_mouth_right
        ],
        "Neutral": [
            (0.41, 0.02), # mouth_width
            (0.10, 0.015),# mouth_height
            (0.28, 0.02), # eyebrow_distance
            (0.20, 0.015),# eyebrow_eye_left
            (0.20, 0.015),# eyebrow_eye_right
            (0.44, 0.02), # mouth_nose_left
            (0.44, 0.02), # mouth_nose_right
            (0.35, 0.02), # lip_chin
            (0.20, 0.02), # forehead_eyebrow
            (0.37, 0.02), # eye_mouth_left
            (0.37, 0.02), # eye_mouth_right
        ]
    }

    for label_idx, emotion in enumerate(emotions):
        profile = profiles[emotion]
        for _ in range(samples_per_class):
            sample = []
            for mean, std in profile:
                val = np.random.normal(mean, std)
                # Ensure no negative ratios
                val = max(0.01, val)
                sample.append(val)
            X.append(sample)
            y.append(label_idx)

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)

def train_and_save_landmark_model(model_path=None):
    """Train the MLP Classifier and save to a joblib file."""
    print("Generating training data...")
    X, y = generate_synthetic_data(samples_per_class=2000)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    print("Training MLP classifier...")
    # Using pipeline to automatically scale features and train MLP
    model = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation='relu',
            solver='adam',
            alpha=0.0001,
            batch_size=128,
            learning_rate_init=0.001,
            max_iter=500,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1
        )
    )

    model.fit(X_train, y_train)

    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test)
    print(f"Landmark Model trained! Training Acc: {train_acc:.4f}, Testing Acc: {test_acc:.4f}")

    # Save the model
    if model_path is None:
        model_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(model_dir, "landmark_model.joblib")
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")
    return model

if __name__ == "__main__":
    train_and_save_landmark_model()
