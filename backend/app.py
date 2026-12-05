import os
import sys
import json
import base64
import time
from contextlib import asynccontextmanager
import numpy as np
import cv2
from fastapi import APIRouter, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Ensure both `uvicorn backend.app:app` (repo root) and `uvicorn app:app` (backend root) work
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from backend.detector import FaceBehaviorDetector, HeadPoseSmoother
    from backend.model import EmotionClassifierManager, TF_AVAILABLE
except ImportError:
    from detector import FaceBehaviorDetector, HeadPoseSmoother
    from model import EmotionClassifierManager, TF_AVAILABLE

detector = None
classifier_manager = None


def get_detector():
    """Lazily initialize and return the FaceBehaviorDetector singleton."""
    global detector
    if detector is None:
        detector = FaceBehaviorDetector()
    return detector


def get_classifier_manager():
    """Lazily initialize and return the EmotionClassifierManager singleton."""
    global classifier_manager
    if classifier_manager is None:
        classifier_manager = EmotionClassifierManager()
    return classifier_manager


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_detector()
    get_classifier_manager()
    yield


app = FastAPI(title="AuraEye Behavior & Attention Analytics Backend", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    frame: str
    mode: str = "landmark"


def _decode_base64_frame(base64_frame: str):
    """Decode a base64 JPEG/PNG data URL or raw base64 string into an OpenCV BGR image."""
    if "," in base64_frame:
        base64_frame = base64_frame.split(",", 1)[1]
    img_bytes = base64.b64decode(base64_frame)
    np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Decoded frame is null")
    return frame


router = APIRouter()


@router.get("/health")
@router.get("/status")
def get_status():
    cm = get_classifier_manager()
    return {
        "status": "online",
        "tensorflow_available": TF_AVAILABLE,
        "cnn_loaded": cm.cnn_model is not None if cm else False,
        "landmark_loaded": cm.landmark_model is not None if cm else False,
        "available_modes": ["landmark", "cnn"] if (cm and cm.cnn_model is not None) else ["landmark"],
    }


@router.post("/analyze")
def analyze_frame(payload: AnalyzeRequest):
    """Stateless HTTP fallback endpoint for single-frame analysis."""
    if not payload.frame:
        raise HTTPException(status_code=400, detail="No frame received")
    try:
        frame = _decode_base64_frame(payload.frame)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to decode image: {exc}") from exc

    t0 = time.time()
    result = get_detector().process_frame(
        frame,
        classifier_mode=payload.mode,
        emotion_classifier=get_classifier_manager(),
    )
    result["latency"] = time.time() - t0
    return result


@router.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    smoother = HeadPoseSmoother(alpha=0.25)
    frame_count = 0
    start_time = time.time()

    try:
        while True:
            data = await websocket.receive_text()
            payload = json.loads(data)

            base64_frame = payload.get("frame")
            classifier_mode = payload.get("mode", "landmark")

            if not base64_frame:
                await websocket.send_text(json.dumps({"error": "No frame received"}))
                continue

            try:
                frame = _decode_base64_frame(base64_frame)
            except Exception as exc:
                await websocket.send_text(json.dumps({"error": f"Failed to decode image: {exc}"}))
                continue

            t0 = time.time()
            result = get_detector().process_frame(
                frame,
                classifier_mode=classifier_mode,
                emotion_classifier=get_classifier_manager(),
                smoother=smoother,
            )
            latency = time.time() - t0

            frame_count += 1
            elapsed = time.time() - start_time
            fps = frame_count / elapsed if elapsed > 0 else 0

            result["latency"] = latency
            result["fps"] = fps

            await websocket.send_text(json.dumps(result))

    except WebSocketDisconnect:
        pass
    except Exception as exc:
        print(f"Error in WebSocket loop: {exc}")
        try:
            await websocket.close()
        except Exception:
            pass


# Expose routes both at root (/ws, /status) and under /api (/api/ws, /api/status)
app.include_router(router)
app.include_router(router, prefix="/api")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
