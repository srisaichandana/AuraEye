import os
import json
import base64
import time
import numpy as np
import cv2
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Adjust paths to ensure we can import other backend files
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.detector import FaceBehaviorDetector
from backend.model import EmotionClassifierManager, TF_AVAILABLE

app = FastAPI(title="AI Behavior & Attention Analytics Backend")

# Enable CORS for frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global instances
detector = FaceBehaviorDetector()
classifier_manager = None

@app.on_event("startup")
async def startup_event():
    global classifier_manager
    print("Initializing Emotion Classifier Manager...")
    classifier_manager = EmotionClassifierManager()
    print("Backend ready.")

@app.get("/status")
def get_status():
    return {
        "status": "online",
        "tensorflow_available": TF_AVAILABLE,
        "cnn_loaded": classifier_manager.cnn_model is not None if classifier_manager else False,
        "landmark_loaded": classifier_manager.landmark_model is not None if classifier_manager else False
    }

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("WebSocket client connected.")
    
    frame_count = 0
    start_time = time.time()
    
    try:
        while True:
            # Receive data from client
            data = await websocket.receive_text()
            payload = json.loads(data)
            
            base64_frame = payload.get("frame")
            classifier_mode = payload.get("mode", "landmark") # default fallback
            
            if not base64_frame:
                await websocket.send_text(json.dumps({"error": "No frame received"}))
                continue
                
            # Decode base64 image
            try:
                # Remove header if present (e.g. "data:image/jpeg;base64,")
                if "," in base64_frame:
                    base64_frame = base64_frame.split(",")[1]
                
                img_bytes = base64.b64decode(base64_frame)
                np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
                frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            except Exception as e:
                await websocket.send_text(json.dumps({"error": f"Failed to decode image: {str(e)}"}))
                continue
                
            if frame is None:
                await websocket.send_text(json.dumps({"error": "Decoded frame is null"}))
                continue
                
            # Process frame using detector and classifier
            t0 = time.time()
            result = detector.process_frame(
                frame, 
                classifier_mode=classifier_mode, 
                emotion_classifier=classifier_manager
            )
            latency = time.time() - t0
            
            # Add performance metrics
            frame_count += 1
            elapsed = time.time() - start_time
            fps = frame_count / elapsed if elapsed > 0 else 0
            
            result["latency"] = latency
            result["fps"] = fps
            
            # Send result back
            await websocket.send_text(json.dumps(result))
            
    except WebSocketDisconnect:
        print("WebSocket client disconnected.")
    except Exception as e:
        print(f"Error in WebSocket loop: {e}")
        try:
            await websocket.close()
        except:
            pass

if __name__ == "__main__":
    import uvicorn
    # Listen on localhost:8000
    uvicorn.run(app, host="127.0.0.1", port=8000)
