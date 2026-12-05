import os
import tempfile
import urllib.request
import cv2
import numpy as np
import joblib

# Optional TensorFlow import to prevent crash on Python 3.14 or if TF install fails
TF_AVAILABLE = False
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Conv2D, MaxPooling2D, AveragePooling2D, Flatten, Dense, Dropout
    TF_AVAILABLE = True
except ImportError:
    print("[WARNING] TensorFlow is not available in this environment. CNN model will be disabled.")

class EmotionClassifierManager:
    def __init__(self):
        self.emotions = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
        self.cnn_model = None
        self.landmark_model = None
        
        # Load weights/models on initialization
        self.init_landmark_model()
        if TF_AVAILABLE:
            self.init_cnn_model()

    def init_cnn_model(self):
        """Build and load pre-trained CNN model for emotion recognition."""
        model_dir = os.path.dirname(os.path.abspath(__file__))
        local_weights_path = os.path.join(model_dir, "facial_expression_model_weights.h5")
        tmp_weights_path = os.path.join(tempfile.gettempdir(), "facial_expression_model_weights.h5")
        weights_path = local_weights_path if os.path.exists(local_weights_path) else (
            local_weights_path if os.access(model_dir, os.W_OK) else tmp_weights_path
        )
        weights_url = "https://github.com/serengil/deepface_models/releases/download/v1.0/facial_expression_model_weights.h5"

        try:
            # 1. Define Model Architecture (DeepFace Emotion Model architecture)
            model = Sequential([
                Conv2D(64, (3, 3), activation='relu', input_shape=(48, 48, 1)),
                Conv2D(64, (3, 3), activation='relu'),
                MaxPooling2D(pool_size=(2, 2)),
                Dropout(0.25),
                
                Conv2D(128, (3, 3), activation='relu'),
                Conv2D(128, (3, 3), activation='relu'),
                MaxPooling2D(pool_size=(2, 2)),
                Dropout(0.25),
                
                Conv2D(256, (3, 3), activation='relu'),
                Conv2D(256, (3, 3), activation='relu'),
                MaxPooling2D(pool_size=(2, 2)),
                Dropout(0.25),
                
                Flatten(),
                Dense(1024, activation='relu'),
                Dropout(0.5),
                Dense(1024, activation='relu'),
                Dropout(0.5),
                Dense(7, activation='softmax')
            ])

            # 2. Check and Download Weights if missing
            if not os.path.exists(weights_path):
                print(f"Downloading pre-trained CNN weights from {weights_url}...")
                print("This might take a few moments (approx. 9.5MB)...")
                # Add headers to avoid potential HTTP 403 Forbidden errors
                req = urllib.request.Request(
                    weights_url, 
                    headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
                )
                with urllib.request.urlopen(req) as response, open(weights_path, 'wb') as out_file:
                    out_file.write(response.read())
                print("CNN weights downloaded successfully.")

            # 3. Load Weights into Model
            model.load_weights(weights_path)
            self.cnn_model = model
            print("CNN Model loaded successfully.")
        except Exception as e:
            print(f"[ERROR] Failed to load CNN model: {e}")
            self.cnn_model = None

    def init_landmark_model(self):
        """Load the pre-trained landmark MLP classifier."""
        model_dir = os.path.dirname(os.path.abspath(__file__))
        local_path = os.path.join(model_dir, "landmark_model.joblib")
        tmp_path = os.path.join(tempfile.gettempdir(), "landmark_model.joblib")
        model_path = local_path if os.path.exists(local_path) else tmp_path

        if os.path.exists(model_path):
            try:
                self.landmark_model = joblib.load(model_path)
                print("Landmark MLP Model loaded successfully.")
            except Exception as e:
                print(f"[ERROR] Failed to load landmark model: {e}")
                self.landmark_model = None
        else:
            print("[INFO] Landmark model weights not found. Running self-train on startup...")
            self.train_landmark_fallback()

    def train_landmark_fallback(self):
        """Train landmark classifier on synthetic data as a reliable fallback."""
        try:
            try:
                from backend.train_landmark_model import train_and_save_landmark_model
            except ImportError:
                from train_landmark_model import train_and_save_landmark_model
            model_dir = os.path.dirname(os.path.abspath(__file__))
            target_path = (
                os.path.join(model_dir, "landmark_model.joblib")
                if os.access(model_dir, os.W_OK)
                else os.path.join(tempfile.gettempdir(), "landmark_model.joblib")
            )
            self.landmark_model = train_and_save_landmark_model(target_path)
            print("Fallback landmark training complete and loaded.")
        except Exception as e:
            print(f"[ERROR] Failed to run fallback landmark training: {e}")

    def predict_cnn(self, cropped_face_bgr):
        """
        Predict emotion probabilities using the TensorFlow CNN model.
        Takes BGR cropped face image, converts to grayscale, resizes to 48x48, normalizes.
        """
        if self.cnn_model is None:
            return None, "CNN Model Unavailable"

        # Preprocess: convert to grayscale
        gray = cv2.cvtColor(cropped_face_bgr, cv2.COLOR_BGR2GRAY)
        
        # Resize to 48x48
        resized = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA)
        
        # Normalize and expand dimensions
        normalized = resized.astype("float32") / 255.0
        input_tensor = np.expand_dims(normalized, axis=0)  # Shape (1, 48, 48)
        input_tensor = np.expand_dims(input_tensor, axis=-1)  # Shape (1, 48, 48, 1)

        # Run inference
        preds = self.cnn_model.predict(input_tensor, verbose=0)[0]
        
        # Format output
        probs = {self.emotions[i]: float(preds[i]) for i in range(len(self.emotions))}
        dominant = self.emotions[np.argmax(preds)]
        
        return probs, dominant

    def predict_landmarks(self, ratios, blendshapes=None):
        """
        Predict emotion probabilities using the Scikit-Learn MLP Landmark classifier,
        optimized with native blendshape scores for extreme accuracy in Happy/Angry states.
        """
        if blendshapes:
            # 1. Native Blendshape-Based Mapping
            smile_l = blendshapes.get("mouthSmileLeft", 0.0)
            smile_r = blendshapes.get("mouthSmileRight", 0.0)
            smile = (smile_l + smile_r) / 2.0

            brow_down_l = blendshapes.get("browDownLeft", 0.0)
            brow_down_r = blendshapes.get("browDownRight", 0.0)
            brow_down = (brow_down_l + brow_down_r) / 2.0

            frown_l = blendshapes.get("mouthFrownLeft", 0.0)
            frown_r = blendshapes.get("mouthFrownRight", 0.0)
            frown = (frown_l + frown_r) / 2.0

            brow_up_l = blendshapes.get("browOuterUpLeft", 0.0)
            brow_up_r = blendshapes.get("browOuterUpRight", 0.0)
            brow_up = (brow_up_l + brow_up_r) / 2.0
            jaw_open = blendshapes.get("jawOpen", 0.0)
            surprise = (brow_up + jaw_open) / 2.0

            sneer_l = blendshapes.get("noseSneerLeft", 0.0)
            sneer_r = blendshapes.get("noseSneerRight", 0.0)
            sneer = (sneer_l + sneer_r) / 2.0

            lip_up_l = blendshapes.get("mouthUpperUpLeft", 0.0)
            lip_up_r = blendshapes.get("mouthUpperUpRight", 0.0)
            lip_up = (lip_up_l + lip_up_r) / 2.0

            disgust = max(sneer * 2.2, lip_up * 1.8)

            inner_brow_up_l = blendshapes.get("browInnerUpLeft", 0.0)
            inner_brow_up_r = blendshapes.get("browInnerUpRight", 0.0)
            inner_brow_up = (inner_brow_up_l + inner_brow_up_r) / 2.0
            fear = (inner_brow_up + blendshapes.get("mouthPucker", 0.0)) / 2.0

            # Calculate raw scores
            probs = {
                "Happy": float(smile) * 1.6,
                "Angry": float(brow_down) * 1.5,
                "Sad": float(frown) * 1.2,
                "Surprise": float(surprise) * 1.3,
                "Disgust": float(disgust),
                "Fear": float(fear) * 1.2,
            }

            # If all other expressions are low, neutral is high
            active_score = sum(probs.values())
            probs["Neutral"] = max(0.12, 1.0 - active_score)

            # Clamp between 0 and 1
            probs = {k: max(0.0, min(1.0, v)) for k, v in probs.items()}

            # Normalize
            total = sum(probs.values())
            if total > 0:
                probs = {k: v / total for k, v in probs.items()}
            else:
                probs = {e: 0.14 for e in self.emotions}
                probs["Neutral"] = 0.16

            # Combine blendshape probabilities with MLP geometric probabilities when available
            if self.landmark_model is not None and ratios is not None:
                try:
                    mlp_preds = self.landmark_model.predict_proba(np.expand_dims(ratios, axis=0))[0]
                    mlp_probs = {self.emotions[i]: float(mlp_preds[i]) for i in range(len(self.emotions))}
                    probs = {
                        e: 0.72 * probs.get(e, 0.0) + 0.28 * mlp_probs.get(e, 0.0)
                        for e in self.emotions
                    }
                    blended_total = sum(probs.values())
                    if blended_total > 0:
                        probs = {k: v / blended_total for k, v in probs.items()}
                except Exception:
                    pass

            dominant = max(probs, key=probs.get)
            return probs, dominant

        # Fallback to Scikit-Learn MLP Model if no blendshapes are passed
        if self.landmark_model is None:
            # Final rule-based fallback if no model exists
            return self._predict_rule_based(ratios)

        # Model expectation: 2D array
        features = np.expand_dims(ratios, axis=0)
        
        # Predict probabilities
        preds = self.landmark_model.predict_proba(features)[0]
        
        # Format output
        probs = {self.emotions[i]: float(preds[i]) for i in range(len(self.emotions))}
        dominant = self.emotions[np.argmax(preds)]
        
        return probs, dominant

    def _predict_rule_based(self, ratios):
        """
        A robust mathematical fallback rule-based classifier if ML model is unavailable.
        ratios indices:
        0: mouth_width, 1: mouth_height, 2: eyebrow_distance,
        3: eyebrow_eye_left, 4: eyebrow_eye_right, 
        5: mouth_nose_left, 6: mouth_nose_right,
        7: lip_chin, 8: forehead_eyebrow,
        9: eye_mouth_left, 10: eye_mouth_right
        """
        mouth_w = ratios[0]
        mouth_h = ratios[1]
        ebrow_dist = ratios[2]
        ebrow_eye = (ratios[3] + ratios[4]) / 2.0
        
        probs = {e: 0.05 for e in self.emotions}
        
        # Hand-tuned heuristics mapping
        # 1. Happy: wide mouth, short mouth height (smile)
        if mouth_w > 0.45 and mouth_h < 0.25:
            probs["Happy"] = 0.70
            probs["Neutral"] = 0.15
        # 2. Surprise: tall open mouth, wide eyebrows
        elif mouth_h > 0.35 and ebrow_dist > 0.35:
            probs["Surprise"] = 0.75
            probs["Fear"] = 0.10
        # 3. Angry: narrowed eyebrow distance, eyebrows close to eyes
        elif ebrow_dist < 0.25 and ebrow_eye < 0.18:
            probs["Angry"] = 0.70
            probs["Neutral"] = 0.15
        # 4. Sad: downturned mouth (small width, slightly open lip-chin)
        elif mouth_w < 0.35 and ebrow_eye > 0.22:
            probs["Sad"] = 0.60
            probs["Neutral"] = 0.20
        # Default Neutral
        else:
            probs["Neutral"] = 0.70
            
        # Normalize probabilities
        total = sum(probs.values())
        probs = {k: v / total for k, v in probs.items()}
        
        dominant = max(probs, key=probs.get)
        return probs, dominant
