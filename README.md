# AuraEye

## AI-Powered Behavior & Attention Analytics Suite

**Live Deployment (Vercel):** https://auraeye-saisrichandana18704-1934s-projects.vercel.app

AuraEye is a real-time AI-powered behavioral analytics platform that captures facial expressions, emotional sentiment, and user attention patterns using computer vision and machine learning techniques. The system provides live emotion detection, focus tracking, engagement analytics, and detailed session reports through an interactive dashboard.

---

## Features

### Real-Time Emotion Detection

Detects the following emotions in real time:

- Happy
- Sad
- Angry
- Surprise
- Fear
- Disgust
- Neutral

### Attention and Focus Tracking

- 3D Head Pose Estimation using OpenCV's `solvePnP`
- Look-away Detection
- Drowsiness Detection
- Blink Tracking
- Yawn Detection
- Real-Time Focus Score Calculation

### Interactive Analytics Dashboard

- Live webcam feed
- MediaPipe face mesh overlay
- Dynamic emotion-reactive interface
- Emotion probability bars
- Sentiment timeline graphs
- Focus metrics and event logs

### Session Report Generation

At the end of every session, AuraEye generates:

- Total focus score
- Dominant emotions & emotion distribution breakdown
- Timeline of events
- Full-session analytics & blink rate
- Downloadable JSON and CSV reports

---

## Architecture & Execution Modes

AuraEye supports two real-time inference engines seamlessly from the same dashboard:

1. **Browser Edge AI (Default)**: Runs MediaPipe `FaceLandmarker` (WebAssembly + WebGL GPU) directly inside the browser at 30+ FPS with zero server round-trip and full on-device privacy.
2. **Cloud FastAPI Pipeline**: Streams frames over WebSockets (`/api/ws`) with automatic HTTP (`/api/analyze`) fallback to a FastAPI backend running MediaPipe Tasks, OpenCV `solvePnP`, and a blendshape + Scikit-Learn MLP ensemble (plus optional TensorFlow CNN locally).

```text
Webcam Feed
      ↓
React Frontend (Vite + MediaPipe Edge AI)
      ├──▶ On-Device WebGL/WASM Inference (Default, 30+ FPS)
      └──▶ Optional Cloud Stream (/api/ws or /api/analyze)
                ↓
           FastAPI Backend (MediaPipe + OpenCV + Sklearn MLP)
      ↓
Live Dashboard, Sustained Drowsiness/Yawn Alerts & JSON/CSV Reports
```

---

## Tech Stack

### Frontend

- React.js
- Vite
- Chart.js
- Lucide React
- Vanilla CSS
- WebSockets

### Backend

- FastAPI
- OpenCV
- MediaPipe Tasks API
- Async WebSocket Server

### Machine Learning

- TensorFlow Keras CNN
- Scikit-Learn MLP Classifier
- MediaPipe Blendshape Analysis

---

## Core Technologies

### MediaPipe Face Landmarker

AuraEye uses Google's MediaPipe Tasks API, which provides:

- 468 facial landmarks
- 52 facial blendshape coefficients
- Head transformation matrices
- Robust performance under varying lighting conditions

### Dual-Model Emotion Classification

#### Deep Learning Model

- TensorFlow Keras CNN
- Trained on the FER2013 dataset
- High prediction accuracy

#### Lightweight Fallback Model

- Scikit-Learn MLP
- Landmark-based geometric features
- Low-latency inference

The application automatically switches between models depending on TensorFlow availability.

---

## Performance Optimizations

### Low-Latency Video Streaming

- Frame Resolution: `320 × 240`
- JPEG Compression Quality: `0.6`
- Average Payload: `<10 KB/frame`
- Frame Rate: `12+ FPS`
- Processing Latency: `15-20 ms/frame`

### Head Pose Stabilization

Implemented:

- Coordinate system correction
- Exponential Moving Average filtering

```python
alpha = 0.25
```

to achieve smooth and stable head tracking.

### Real-World Calibration

Attention thresholds:

```text
Pitch Down : -32°
Pitch Up   : +15°
Yaw        : ±20°
```

These thresholds reduce false positives caused by webcam placement above the monitor.

---

## Dashboard Features

- Live webcam feed
- Emotion bars
- Focus score
- Face mesh rendering
- Look direction visualization
- Session analytics
- Downloadable reports

---

## Project Structure

```text
AuraEye
│
├── backend
│   ├── app.py
│   ├── emotion_model.py
│   ├── attention.py
│   ├── websocket_handler.py
│   └── models/
│
├── frontend
│   ├── src/
│   ├── components/
│   ├── pages/
│   └── assets/
│
├── README.md
├── requirements.txt
└── package.json
```

---

## Installation

### Clone the Repository

```bash
git clone https://github.com/<your-username>/AuraEye.git
cd AuraEye
```

### Backend Setup

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the backend server:

```bash
.venv\Scripts\python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

### Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

### Run the Application

Open:

```text
http://localhost:5173
```

Click **Start Live Analytics** and allow webcam permissions.

---

## Use Cases

- Online Learning Analytics
- Remote Employee Engagement Monitoring
- Interview Attention Analysis
- Driver Drowsiness Detection
- Human-Computer Interaction Research
- Cognitive Behavior Studies

---

## Future Improvements

- Multi-person emotion tracking
- Eye gaze estimation
- Speech sentiment analysis
- User authentication and cloud reports
- Historical analytics dashboard
- Mobile application support

---

## Challenges Solved

- Low-latency video streaming
- Head pose coordinate inversion
- Real-world camera calibration
- Emotion sensitivity tuning using blendshapes
- Robust dual-model fallback architecture

---

## Author

**P. S. S. Chandana**  
B.Tech in Computer Science
Indian Institute of Information Technology, Lucknow

GitHub: https://github.com/srisaichandana  
LinkedIn: https://www.linkedin.com/in/saisrichandana-pappala/

---

If you found this project useful or interesting, consider giving the repository a star.
