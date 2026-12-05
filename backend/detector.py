import os
import tempfile
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import math


class HeadPoseSmoother:
    """Per-session EMA smoother for head pose angles."""

    def __init__(self, alpha=0.25):
        self.alpha = alpha
        self.pitch = None
        self.yaw = None
        self.roll = None

    def update(self, raw_pitch, raw_yaw, raw_roll):
        if self.pitch is None:
            self.pitch = raw_pitch
            self.yaw = raw_yaw
            self.roll = raw_roll
        else:
            a = self.alpha
            self.pitch = self.pitch * (1.0 - a) + raw_pitch * a
            self.yaw = self.yaw * (1.0 - a) + raw_yaw * a
            self.roll = self.roll * (1.0 - a) + raw_roll * a
        return self.pitch, self.yaw, self.roll


class FaceBehaviorDetector:
    def __init__(self):
        # 1. Resolve writable model path (serverless environments only allow writes in /tmp)
        model_dir = os.path.dirname(os.path.abspath(__file__))
        local_model_path = os.path.join(model_dir, "face_landmarker.task")
        tmp_model_path = os.path.join(tempfile.gettempdir(), "face_landmarker.task")
        model_path = local_model_path if os.path.exists(local_model_path) else (
            local_model_path if os.access(model_dir, os.W_OK) else tmp_model_path
        )
        model_url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

        if not os.path.exists(model_path):
            print(f"Downloading face landmarker task model from {model_url} to {model_path}...")
            req = urllib.request.Request(
                model_url,
                headers={'User-Agent': 'Mozilla/5.0'}
            )
            with urllib.request.urlopen(req, timeout=30) as response, open(model_path, 'wb') as out_file:
                out_file.write(response.read())
            print("Face landmarker task model downloaded successfully.")

        # 2. Setup options for the new Tasks API
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=1
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)
        print("MediaPipe Tasks FaceLandmarker initialized.")
        
        # 3D Generic Face Model Coordinates for PnP Head Pose Estimation
        # (Calibrated such that Y increases downwards to match 2D image coordinates)
        self.model_points_3d = np.array([
            (0.0, 0.0, 0.0),             # Nose tip
            (0.0, 330.0, -65.0),         # Chin (below nose -> positive Y)
            (-225.0, -170.0, -135.0),    # Left eye corner (above nose -> negative Y)
            (225.0, -170.0, -135.0),     # Right eye corner (above nose -> negative Y)
            (-150.0, 150.0, -125.0),     # Left mouth corner (below nose -> positive Y)
            (150.0, 150.0, -125.0)       # Right mouth corner (below nose -> positive Y)
        ], dtype=np.float32)

    def estimate_head_pose(self, landmarks, img_w, img_h):
        """
        Estimate head orientation (pitch, yaw, roll) using Perspective-n-Point.
        """
        # Selected 2D landmark indices corresponding to model_points_3d
        # Nose (1), Chin (152), Left Eye Outer (33), Right Eye Outer (263), Left Mouth (61), Right Mouth (291)
        image_points_2d = np.array([
            (landmarks[1].x * img_w, landmarks[1].y * img_h),
            (landmarks[152].x * img_w, landmarks[152].y * img_h),
            (landmarks[33].x * img_w, landmarks[33].y * img_h),
            (landmarks[263].x * img_w, landmarks[263].y * img_h),
            (landmarks[61].x * img_w, landmarks[61].y * img_h),
            (landmarks[291].x * img_w, landmarks[291].y * img_h)
        ], dtype=np.float32)

        # Camera intrinsics approximation
        focal_length = img_w
        center = (img_w / 2, img_h / 2)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float32)

        dist_coeffs = np.zeros((4, 1))
        
        success, rvec, tvec = cv2.solvePnP(
            self.model_points_3d, 
            image_points_2d, 
            camera_matrix, 
            dist_coeffs, 
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            return 0.0, 0.0, 0.0, None

        # Euler angles from rotation matrix
        rmat, _ = cv2.Rodrigues(rvec)
        sy = math.sqrt(rmat[0,0] * rmat[0,0] + rmat[1,0] * rmat[1,0])
        singular = sy < 1e-6

        if not singular:
            x = math.atan2(rmat[2,1], rmat[2,2])
            y = math.atan2(-rmat[2,0], sy)
            z = math.atan2(rmat[1,0], rmat[0,0])
        else:
            x = math.atan2(-rmat[1,2], rmat[1,1])
            y = math.atan2(-rmat[2,0], sy)
            z = 0

        pitch = math.degrees(x)
        yaw = math.degrees(y)
        roll = math.degrees(z)

        # Project look vector nose line
        axis_3d = np.array([
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 150.0)
        ], dtype=np.float32)
        
        image_points_projected, _ = cv2.projectPoints(
            axis_3d, rvec, tvec, camera_matrix, dist_coeffs
        )
        
        nose_endpoint_2d = (
            int(image_points_projected[1][0][0]),
            int(image_points_projected[1][0][1])
        )
        nose_startpoint_2d = (
            int(image_points_2d[0][0]),
            int(image_points_2d[0][1])
        )

        pose_axis = {
            "start": nose_startpoint_2d,
            "end": nose_endpoint_2d
        }

        return pitch, yaw, roll, pose_axis

    def extract_landmark_ratios(self, landmarks):
        """
        Extract scale-invariant geometric distance ratios.
        """
        pts = np.array([[l.x, l.y, l.z] for l in landmarks])
        
        face_width = np.linalg.norm(pts[454] - pts[234])
        face_height = np.linalg.norm(pts[10] - pts[152])
        scale = max(1e-6, (face_width + face_height) / 2.0)

        mouth_width = np.linalg.norm(pts[61] - pts[291]) / scale
        mouth_height = np.linalg.norm(pts[0] - pts[17]) / scale
        eyebrow_distance = np.linalg.norm(pts[70] - pts[300]) / scale
        eyebrow_eye_left = np.linalg.norm(pts[52] - pts[159]) / scale
        eyebrow_eye_right = np.linalg.norm(pts[282] - pts[386]) / scale
        mouth_nose_left = np.linalg.norm(pts[61] - pts[1]) / scale
        mouth_nose_right = np.linalg.norm(pts[291] - pts[1]) / scale
        lip_chin = np.linalg.norm(pts[17] - pts[152]) / scale
        forehead_eyebrow = np.linalg.norm(pts[10] - pts[9]) / scale
        eye_mouth_left = np.linalg.norm(pts[33] - pts[61]) / scale
        eye_mouth_right = np.linalg.norm(pts[263] - pts[291]) / scale

        features = [
            mouth_width, mouth_height, eyebrow_distance,
            eyebrow_eye_left, eyebrow_eye_right,
            mouth_nose_left, mouth_nose_right,
            lip_chin, forehead_eyebrow,
            eye_mouth_left, eye_mouth_right
        ]

        return np.array(features, dtype=np.float32)

    def process_frame(self, frame, classifier_mode="landmark", emotion_classifier=None, smoother=None):
        """
        Process BGR frame using the new Tasks API.
        """
        h, w, c = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Convert to MediaPipe Image object
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Run detection
        results = self.landmarker.detect(mp_image)

        if not results.face_landmarks:
            return {"face_detected": False}

        # Focus on the first face
        face_landmarks = results.face_landmarks[0]

        # Extract blendshapes
        blendshapes = {}
        if results.face_blendshapes:
            for category in results.face_blendshapes[0]:
                blendshapes[category.category_name] = category.score

        # Get Bounding Box
        coords_x = [l.x for l in face_landmarks]
        coords_y = [l.y for l in face_landmarks]
        xmin, xmax = int(min(coords_x) * w), int(max(coords_x) * w)
        ymin, ymax = int(min(coords_y) * h), int(max(coords_y) * h)
        
        xmin = max(0, xmin)
        ymin = max(0, ymin)
        xmax = min(w, xmax)
        ymax = min(h, ymax)
        cropped_face = frame[ymin:ymax, xmin:xmax]

        # Map blendshapes to EAR and MOR metrics
        # eyeBlinkLeft and eyeBlinkRight values range from 0.0 (open) to 1.0 (closed)
        eye_blink_left = blendshapes.get("eyeBlinkLeft", 0.0)
        eye_blink_right = blendshapes.get("eyeBlinkRight", 0.0)
        jaw_open = blendshapes.get("jawOpen", 0.0)

        # Approximate EAR where 0.35 is open and 0.05 is closed
        ear = 0.35 - (max(eye_blink_left, eye_blink_right) * 0.30)
        # Approximate MOR
        mor = jaw_open

        # Determine eye and mouth status
        eyes_closed = eye_blink_left > 0.55 or eye_blink_right > 0.55
        yawning = jaw_open > 0.55

        # Head Pose estimation (using corrected coordinate systems)
        raw_pitch, raw_yaw, raw_roll, pose_axis = self.estimate_head_pose(face_landmarks, w, h)

        # Exponential Moving Average (EMA) to filter out high-frequency noise/jitter
        # Use caller-supplied smoother for session isolation across concurrent clients
        if smoother is not None:
            pitch, yaw, roll = smoother.update(raw_pitch, raw_yaw, raw_roll)
        else:
            if not hasattr(self, 'pitch_ema'):
                self.pitch_ema = raw_pitch
                self.yaw_ema = raw_yaw
                self.roll_ema = raw_roll
            else:
                alpha = 0.25
                self.pitch_ema = self.pitch_ema * (1.0 - alpha) + raw_pitch * alpha
                self.yaw_ema = self.yaw_ema * (1.0 - alpha) + raw_yaw * alpha
                self.roll_ema = self.roll_ema * (1.0 - alpha) + raw_roll * alpha
            pitch, yaw, roll = self.pitch_ema, self.yaw_ema, self.roll_ema

        # Focus thresholds calibrated for screen use:
        # Looking straight: angles around 0°
        # Looking down at screen: positive pitch (allow up to +28.0°)
        # Looking up: negative pitch (limit to -16.0°)
        # Looking left/right: yaw limit (±20.0°)
        is_looking_away = (
            abs(yaw) > 20.0 or 
            pitch < -16.0 or 
            pitch > 28.0
        )

        # Emotion predictions fallback
        emotions = {
            "Angry": 0.14, "Disgust": 0.01, "Fear": 0.05, 
            "Happy": 0.15, "Sad": 0.10, "Surprise": 0.05, "Neutral": 0.50
        }
        dominant_emotion = "Neutral"

        if emotion_classifier is not None:
            if classifier_mode == "cnn" and cropped_face.size > 0:
                try:
                    emotions, dominant_emotion = emotion_classifier.predict_cnn(cropped_face)
                except Exception as e:
                    print(f"Error during CNN prediction: {e}")
            else:
                # Landmark MLP prediction
                try:
                    ratios = self.extract_landmark_ratios(face_landmarks)
                    emotions, dominant_emotion = emotion_classifier.predict_landmarks(ratios, blendshapes)
                except Exception as e:
                    print(f"Error during landmark prediction: {e}")

        # Send subsets of key landmarks
        outline_indices = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
        lips_indices = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
        left_eye_indices = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        right_eye_indices = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        left_eyebrow_indices = [276, 283, 282, 295, 285, 300, 293, 334, 296, 336]
        right_eyebrow_indices = [46, 53, 52, 65, 55, 70, 63, 105, 66, 107]
        nose_indices = [1, 2, 98, 327, 278, 48, 220, 440, 4, 5, 6, 197, 195, 168, 8]

        landmark_subsets = {}
        for name, idxs in [
            ("outline", outline_indices),
            ("lips", lips_indices),
            ("left_eye", left_eye_indices),
            ("right_eye", right_eye_indices),
            ("left_eyebrow", left_eyebrow_indices),
            ("right_eyebrow", right_eyebrow_indices),
            ("nose", nose_indices)
        ]:
            landmark_subsets[name] = [{"x": face_landmarks[idx].x, "y": face_landmarks[idx].y} for idx in idxs]

        return {
            "face_detected": True,
            "bbox": {"xmin": xmin/w, "ymin": ymin/h, "xmax": xmax/w, "ymax": ymax/h},
            "landmarks": landmark_subsets,
            "metrics": {
                "ear": float(ear),
                "mor": float(mor),
                "eyes_closed": bool(eyes_closed),
                "yawning": bool(yawning),
            },
            "pose": {
                "pitch": float(pitch),
                "yaw": float(yaw),
                "roll": float(roll),
                "is_looking_away": bool(is_looking_away),
                "axis": {
                    "start": {"x": pose_axis["start"][0] / w, "y": pose_axis["start"][1] / h} if pose_axis else None,
                    "end": {"x": pose_axis["end"][0] / w, "y": pose_axis["end"][1] / h} if pose_axis else None,
                }
            },
            "emotions": emotions,
            "dominant_emotion": dominant_emotion
        }
