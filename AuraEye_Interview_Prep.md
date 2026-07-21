# AuraEye Focus Suite: Complete Interview Preparation Guide

This document is a comprehensive, highly-detailed guide to help you master the **AuraEye Focus Suite** project. It covers the core concept, technical stack, system architecture, mathematical & machine learning pipelines, optimizations, and a simulated Q&A section with the exact questions an interviewer is likely to ask.

---

## 1. Project Overview & Pitch
**AuraEye Focus Suite** is a real-time, AI-powered biometric analytics application designed to track user attentiveness, engagement, and emotional states. It is built as a client-server web application that processes webcam feeds in real time to detect:
1. **Attention & Engagement**: Calculates if the user is looking at the screen or looking away.
2. **Drowsiness & Fatigue**: Detects blinking rate, long eye closure (drowsiness), and yawning.
3. **Emotion & Sentiment**: Computes probabilities for 7 dominant emotions (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral) to gauge user sentiment.
4. **Session Analytics**: Aggregates all real-time events into a downloadable session report with metrics, charts, and alert timelines.

### The Pitch
> *"AuraEye is an edge-optimized biometric suite that solves the latency and CPU bottleneck of real-time video analytics. By employing a hybrid pipeline—using MediaPipe Tasks on the backend to estimate 3D head pose and extract scale-invariant landmarks, and running a dual-classifier framework (a lightweight Landmark MLP/Blendshape mapping vs. a deep TensorFlow CNN)—it delivers smooth 12+ FPS analytics. It's highly applicable in e-learning monitoring, driver safety, remote examinations, and user experience testing."*

---

## 2. Technical Stack
The project is split into a modern, responsive React frontend and a high-performance Python backend.

### Frontend (Client-side)
* **Core Framework**: React (v19) initialized with Vite (v8) for fast building and HMR (Hot Module Replacement).
* **Styling**: Vanilla CSS with CSS custom variables for dynamic, emotion-driven themes (e.g., the dashboard's glow and background colors change dynamically depending on the user's current dominant emotion).
* **Webcam Capture**: `navigator.mediaDevices.getUserMedia` for video stream access.
* **Canvas API**: Overlaying real-time annotations (bounding boxes, landmark meshes, 3D looking vectors) directly onto the video.
* **Charts & Data Viz**: `Chart.js` (via `react-chartjs-2`) for real-time probability bars and scrolling time-series sentiment timelines.
* **Icons**: `lucide-react`.

### Backend (Server-side)
* **Core API Framework**: FastAPI for high performance and native asynchronous support.
* **Network Protocol**: WebSockets for low-latency, bidirectional, real-time frame streaming.
* **Computer Vision**: OpenCV (`opencv-python`) for image decoding, cropping, resizing, and colorspace transformations.
* **Landmark Mesh & Blendshapes**: Google **MediaPipe Tasks API (FaceLandmarker)** for tracking 468+ 3D landmarks and 52 facial blendshapes.
* **Deep Learning (CNN)**: TensorFlow/Keras for the CNN model (trained on the FER2013 dataset) to predict facial emotions from raw face crops.
* **Lightweight Machine Learning**: Scikit-Learn (`MLPClassifier`) for landmark ratio-based emotion classification when the CNN is disabled, and joblib for model serialization.

---

## 3. Detailed Architecture & Real-Time Pipeline

The core challenge of real-time web-based computer vision is **latency and bandwidth**. AuraEye overcomes this with a custom-engineered streaming pipeline:

```mermaid
sequenceDiagram
    participant Client as React Frontend
    participant Server as FastAPI Backend
    participant MP as MediaPipe FaceLandmarker
    participant ML as Emotion Classifiers (CNN/MLP)

    Note over Client: User starts Session
    Client->>Server: Establishes WebSocket connection (`/ws`)
    loop Frame Streaming (~12 FPS)
        Note over Client: Captures frame from Webcam
        Note over Client: Downsamples to 320x240 @ 0.6 JPEG quality
        Client->>Server: Sends base64 JSON payload: { frame, mode }
        Server->>Server: Decodes base64 string to OpenCV BGR image
        Server->>MP: Feeds RGB frame to MediaPipe Tasks API
        MP-->>Server: Returns 3D Landmarks & Blendshape coefficients
        
        rect rgb[Biometrics Engine]
            Server->>Server: Solves Perspective-n-Point (solvePnP) for Head Pose
            Server->>Server: Smoothes angles (Pitch/Yaw/Roll) via Exponential Moving Average (EMA)
            Server->>Server: Computes scale-invariant geometric ratios
            Server->>Server: Calculates EAR (Eye) & MOR (Mouth) values
        end

        rect rgb[Emotion Inference]
            alt mode == "cnn"
                Server->>Server: Crops face bounding box & converts to grayscale
                Server->>Server: Resizes to 48x48 & normalizes [0, 1]
                Server->>ML: Predicts using Keras CNN
                ML-->>Server: Returns 7-class emotion probabilities
            else mode == "landmark"
                Server->>ML: Maps blendshape weights or predicts via MLP Classifier
                ML-->>Server: Returns 7-class emotion probabilities
            end
        end

        Server-->>Client: Returns JSON response: { face_detected, bbox, landmarks, metrics, pose, emotions, dominant_emotion, latency, fps }
        Note over Client: Renders canvas overlays (Face Mesh, Bounding Box, Look Vector)
        Note over Client: Updates state: blink count, yawn count, focus rate
        Note over Client: Updates rolling charts & dynamic theme
    end
```

### The WebSocket Frame Cycle
1. **Capture & Downsampling**: The frontend retrieves a $640 \times 480$ video frame. Instead of sending this large image, it draws it to an offscreen canvas at $320 \times 240$ and exports it as a JPEG with `0.6` quality. This **reduces payload size by over 85%**, preserving network bandwidth while remaining highly accurate for facial mesh detection.
2. **Throttling**: The client uses `requestAnimationFrame` and `setTimeout` to limit frame sending to **~12 FPS**. This prevents network congestion and ensures smooth, real-time rendering.
3. **Payload**: The frame is sent as a Base64-encoded string alongside the selected classifier mode (`landmark` or `cnn`).
4. **Backend Processing**: FastAPI handles the connection asynchronously. It decodes the image, runs the analytics, and measures latency.
5. **Bandwidth Optimization**: Instead of sending all 468+ 3D landmarks back to the client (which would bloat the WebSocket response), the backend filters and sends only **specific semantic subsets** (outline, lips, eyes, eyebrows, nose).

---

## 4. Biometrics & Machine Learning Engineering

This is the most technical part of the project. Be prepared to explain these concepts in detail.

### A. Face Mesh & Landmark Subsetting
AuraEye leverages **MediaPipe's FaceLandmarker** (from the new Google Tasks API). It uses the pre-compiled `face_landmarker.task` model to locate 3D face coordinates.
* **Coordinate Space**: The landmarks are normalized $(x, y, z)$ coordinates relative to the bounding box.
* **Subsetting**: To save network bandwidth, the backend maps raw coordinates into specific facial parts:
  * Outline (36 indices)
  * Lips (20 indices)
  * Left/Right Eye (16 indices each)
  * Left/Right Eyebrow (10 indices each)
  * Nose (15 indices)

### B. Head Pose Estimation via Perspective-n-Point (PnP)
To determine if a user is looking at the screen or looking away, the backend calculates the 3D orientation of the head (Pitch, Yaw, Roll).
1. **3D World Coordinates**: The system defines a 3D generic model of a face using 6 key reference points (nose tip, chin, left/right eye outer corners, left/right mouth corners).
2. **2D Image Coordinates**: The corresponding 2D coordinates are extracted from the real-time MediaPipe face landmarks.
3. **Camera Matrix**: An intrinsic camera matrix is approximated using the image width as the focal length and the image center as the principal point.
4. **PnP Solver**: OpenCV’s `cv2.solvePnP` is called with these coordinates. It computes the rotation vector (`rvec`) and translation vector (`tvec`) that project the 3D face model onto the 2D camera view.
5. **Euler Angles**: The rotation vector is converted to a $3 \times 3$ rotation matrix using the Rodrigues formula (`cv2.Rodrigues`). The Euler angles are then derived:
   * **Pitch**: Nodding up/down.
   * **Yaw**: Turning left/right.
   * **Roll**: Tilting side-to-side.
6. **Exponential Moving Average (EMA) Filter**: To eliminate high-frequency noise and webcam jitter, the angles are smoothed in real time:
   $$\theta_{\text{smoothed}} = (1 - \alpha) \cdot \theta_{\text{smoothed}} + \alpha \cdot \theta_{\text{raw}}$$
   where the smoothing factor $\alpha$ is set to `0.25`.
7. **Look Vector Projection**: Using `cv2.projectPoints`, a 3D axis extending 150 units straight out of the nose tip is projected back onto the 2D image coordinates. The frontend draws this line in green to visually show where the user is looking.
8. **Attention Classification**: The system flags the user as "looking away" (distracted) if:
   * Yaw (left/right) exceeds $\pm 20^\circ$.
   * Pitch (up/down) is less than $-16^\circ$ (looking too far up) or greater than $+28^\circ$ (looking too far down, beyond the screen range).

### C. Drowsiness & Yawning Detection
The backend calculates indicators for tiredness:
* **EAR (Eye Aspect Ratio) Approximation**: Instead of manual coordinate distance math, the backend maps MediaPipe's native blendshapes `eyeBlinkLeft` and `eyeBlinkRight` (which range from `0.0` for fully open to `1.0` for fully closed) to approximate EAR:
  $$\text{EAR} = 0.35 - (\max(\text{blink}_{\text{left}}, \text{blink}_{\text{right}}) \times 0.30)$$
  If the blink score exceeds `0.55`, the eyes are flagged as closed.
* **MOR (Mouth Open Ratio) Approximation**: Mapped directly to the native `jawOpen` blendshape. If it exceeds `0.55`, a yawn is flagged.
* **Client-side State Transitions**: The frontend keeps track of the previous state. A blink or yawn counter is incremented only during transitions (e.g., from `open` to `closed` and back), preventing double-counting across consecutive frames.

### D. Dual-Classifier Emotion Framework
A major highlight of AuraEye is its **hybrid approach to emotion recognition**. It can toggle between:

#### 1. Landmark Mode (Default / CPU-Optimized)
This is an edge-friendly approach. It maps emotions using two backup strategies:
* **Native Blendshape Mapping**: It leverages 10+ blendshape coefficients returned directly by MediaPipe (like `mouthSmileLeft`, `browDownLeft`, `mouthFrownLeft`, `browOuterUpLeft`, `noseSneerLeft`, and `mouthPucker`). These are combined mathematically to output confidence scores for Happy, Angry, Sad, Surprise, Disgust, and Fear. Neutral is computed as the remaining probability space.
* **MLP Classifier Model**: If blendshapes aren't used, the backend calculates **11 scale-invariant geometric ratios** (like mouth width/height, eyebrow-to-eye distance, forehead-to-eyebrow, etc., all normalized by the face scale) and feeds them into a Scikit-Learn **Multi-Layer Perceptron (MLP)**.
  * *Architecture*: Pipeline of `StandardScaler` + `MLPClassifier` with hidden layers of `(64, 32)` and ReLU activations.
  * *Training*: Fully trained on **synthetic data** generated from statistical distribution profiles representing standard geometric expressions of different emotions (see [train_landmark_model.py](file:///c:/FE%20Detection/backend/train_landmark_model.py)).
* **Rule-based Fallback**: If the `.joblib` model file is missing and training fails, a hardcoded rule-based classifier evaluates the ratios mathematically.

#### 2. CNN Mode (Deep Learning / GPU-Accelerated)
When deep inference is selected:
* **Preprocessing**: The face bounding box is cropped from the BGR image, converted to grayscale, resized to $48 \times 48$ pixels, and normalized to range $[0, 1]$.
* **Architecture**: A deep CNN matching the **DeepFace** emotion model structure:
  * 3 blocks of double Conv2D layers with Relu activations (64, 128, 256 filters) followed by MaxPooling2D and Dropout (0.25) to prevent overfitting.
  * Flattening layer.
  * 2 Dense layers of 1024 units with Dropout (0.5).
  * A final Dense layer of 7 units with Softmax activation.
* **Weights**: Dynamically downloads and loads pre-trained weights (`facial_expression_model_weights.h5`) trained on the **FER2013** dataset.

---

## 5. Session Analytics & Reporting
When a user stops an analytics session:
* The WebSocket is safely closed.
* The frontend aggregates the rolling history of all frames.
* It calculates the **Attention Rate** (percentage of frames where the user was both looking at the screen and had eyes open):
  $$\text{Attention Rate} = \frac{\text{Focused Frames}}{\text{Total Session Frames}} \times 100$$
* It computes the **Dominant Emotion** prevalence by tallying predictions.
* It builds a timeline log of occurrences (e.g. `[12s] Drowsiness Alert: Eyes Closed`, `[24s] User Distracted (Looked Away)`).
* It allows the user to download a comprehensive `.json` file containing all the raw session data, event logs, and averages.

---

## 6. Simulated Interview Q&A

### Q1: What is the high-level architecture of AuraEye?
**Answer:**
> "AuraEye is built on a client-server architecture using a React frontend and a FastAPI backend. The frontend captures webcam video frames using the HTML5 MediaDevices API, downsamples them to 320x240 pixels to save bandwidth, and streams them to the backend over a WebSocket connection at around 12 FPS. The FastAPI backend decodes the frames, runs them through MediaPipe FaceLandmarker to extract 3D landmarks, computes biometric statistics (head pose, eye/mouth ratios), runs an emotion classifier, and sends the structured analysis back to the client. The frontend then renders canvas overlays and updates charts in real time."

### Q2: Why did you choose WebSockets instead of standard HTTP POST requests?
**Answer:**
> "Standard HTTP POST requests introduce significant overhead because a new TCP connection (and TLS handshake) has to be established for every single frame. This would cause high latency and make real-time interaction (10+ FPS) impossible. WebSockets establish a single persistent, bidirectional TCP connection. This reduces headers and allows us to stream frames and retrieve predictions with minimal latency—typically under 30–50ms round-trip on a local network."

### Q3: How does the head pose estimation work?
**Answer:**
> "We estimate the head pose using the Perspective-n-Point (PnP) algorithm. We define six key 3D coordinates representing a generic face (nose tip, chin, eyes, and mouth corners) and map them to the corresponding 2D coordinates returned by MediaPipe. Using OpenCV's `solvePnP`, we calculate the rotation vector (`rvec`) and translation vector (`tvec`) relative to the camera. We apply the Rodrigues formula to get the rotation matrix and extract Euler angles (Pitch, Yaw, Roll). To prevent camera jitter from causing visual noise, we pass the angles through an Exponential Moving Average (EMA) filter with a smoothing factor of 0.25."

### Q4: What is the dual-classifier approach for emotion recognition?
**Answer:**
> "To make the application robust on both low-power edge devices and servers, I implemented a dual-classifier system.
> 1. **Landmark CPU Mode**: A lightweight, fast classifier. It maps MediaPipe's 52 facial blendshapes directly to emotion intensities, or extracts 11 scale-invariant geometric ratios from the 3D face mesh and feeds them into a Scikit-Learn Multi-Layer Perceptron (MLP). It runs in milliseconds on standard CPUs.
> 2. **CNN Deep Mode**: A traditional deep learning model. It crops the user's face, converts it to grayscale, resizes it to 48x48, and processes it through a Keras Convolutional Neural Network (based on the DeepFace architecture) loaded with pre-trained weights from the FER2013 dataset. It provides rich feature extraction but requires more computational resources."

### Q5: How is the MLP Landmark model trained?
**Answer:**
> "The Landmark MLP is trained using Scikit-Learn. Since capturing thousands of labeled FaceMesh coordinates is difficult, we generated a synthetic dataset of 14,000 samples (2,000 per emotion class). We defined standard geometric ratio profiles (mean and standard deviation) for each of the 7 emotions based on facial expression research—for instance, 'Happy' has a wider mouth and shorter eye-to-mouth distance, while 'Surprise' has a very high mouth height and arched eyebrows. We trained a pipeline consisting of a `StandardScaler` and an `MLPClassifier` with hidden layers of size `(64, 32)` using the Adam optimizer and early stopping, achieving high validation accuracy."

### Q6: What are the 'scale-invariant geometric ratios' you calculated?
**Answer:**
> "When using raw coordinate distances, the values change if the user moves closer to or further from the camera. To make the classification scale-invariant, we calculate the absolute face scale as the average of the face width (distance between left and right temple landmarks) and face height (forehead to chin). All extracted features—such as mouth width, mouth height, eyebrow distance, and eye-to-mouth distance—are divided by this scale. This guarantees that the MLP model receives consistent features regardless of the user's distance from the webcam."

### Q7: If you had more time, what improvements would you make?
**Answer:**
> "I would focus on three areas:
> 1. **Client-side inference**: I would port the landmark MLP classifier to TensorFlow.js or ONNX Runtime to run emotion classification directly in the browser. This would eliminate the server-side GPU/CPU requirements for the landmark mode.
> 2. **Sequence modeling**: Instead of predicting emotions frame-by-frame, I would implement an LSTM or GRU network on the backend to capture temporal facial changes over 1–2 seconds, which makes emotion detection much more natural and robust.
> 3. **WebRTC Integration**: For production deployments, I would replace WebSockets with WebRTC (using data channels or media streams), which is specifically optimized for low-latency video streaming and handles network jitter much better."

---

## 7. Key Files to Reference in the Codebase

During your interview walkthrough, you can open and refer directly to these files:
* **Backend Entry Point**: [app.py](file:///c:/FE%20Detection/backend/app.py) — Shows FastAPI configuration, WebSocket lifecycle, base64 decoding, and main loop.
* **Computer Vision Logic**: [detector.py](file:///c:/FE%20Detection/backend/detector.py) — Contains the `FaceBehaviorDetector` class, `estimate_head_pose` (PnP solver), `extract_landmark_ratios`, and the main `process_frame` pipeline.
* **Emotion Models Manager**: [model.py](file:///c:/FE%20Detection/backend/model.py) — Contains the `EmotionClassifierManager`, CNN architecture configuration, blendshape mapping equations, Scikit-learn MLP loading, and rule-based fallbacks.
* **Model Training Script**: [train_landmark_model.py](file:///c:/FE%20Detection/backend/train_landmark_model.py) — Contains the synthetic dataset generator and the Scikit-learn MLP training pipeline.
* **Frontend Controller**: [App.jsx](file:///c:/FE%20Detection/frontend/src/App.jsx) — Manages the state, connects WebSockets, calculates aggregate focus rates, and handles session transitions.
* **Video Feed Component**: [WebcamStream.jsx](file:///c:/FE%20Detection/frontend/src/components/WebcamStream.jsx) — Performs camera acquisition, canvas overlays (drawing face mesh, pose axis, and bounding boxes), and base64 downsampled frame transmission.
