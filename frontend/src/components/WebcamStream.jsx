import React, { useRef, useEffect, useState } from 'react';
import { Camera, CameraOff, AlertTriangle, Eye, ShieldAlert } from 'lucide-react';

const WebcamStream = ({ 
  wsConnected, 
  sendFrame, 
  lastResult, 
  isSessionActive, 
  startSession, 
  stopSession,
  classifierMode,
  setClassifierMode
}) => {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const [hasWebcam, setHasWebcam] = useState(false);
  const [stream, setStream] = useState(null);
  const [fpsVal, setFpsVal] = useState(0);

  // Initialize Webcam
  useEffect(() => {
    if (isSessionActive) {
      navigator.mediaDevices.getUserMedia({ 
        video: { width: 640, height: 480, frameRate: { ideal: 15 } }, 
        audio: false 
      })
      .then((mediaStream) => {
        setStream(mediaStream);
        if (videoRef.current) {
          videoRef.current.srcObject = mediaStream;
        }
        setHasWebcam(true);
      })
      .catch((err) => {
        console.error("Error accessing webcam:", err);
        setHasWebcam(false);
      });
    } else {
      if (stream) {
        stream.getTracks().forEach(track => track.stop());
        setStream(null);
      }
      if (videoRef.current) {
        videoRef.current.srcObject = null;
      }
    }

    return () => {
      if (stream) {
        stream.getTracks().forEach(track => track.stop());
      }
    };
  }, [isSessionActive]);

  // Frame sender loop
  useEffect(() => {
    let frameId;
    const sendLoop = () => {
      if (isSessionActive && wsConnected && videoRef.current && videoRef.current.readyState === 4) {
        // Create offscreen canvas to scale and convert frame to base64 JPEG
        const tempCanvas = document.createElement('canvas');
        tempCanvas.width = 320; // 320x240 is perfect: reduces network bandwidth, fast processing, highly accurate!
        tempCanvas.height = 240;
        const ctx = tempCanvas.getContext('2d');
        
        // Draw video frame to canvas
        ctx.drawImage(videoRef.current, 0, 0, tempCanvas.width, tempCanvas.height);
        
        // Export to JPEG base64
        const dataUrl = tempCanvas.toDataURL('image/jpeg', 0.6); // 0.6 quality is optimal
        sendFrame(dataUrl);
      }
      // Limit sending frequency to ~12 FPS to avoid WebSocket congestion
      setTimeout(() => {
        frameId = requestAnimationFrame(sendLoop);
      }, 80);
    };

    if (isSessionActive && wsConnected) {
      frameId = requestAnimationFrame(sendLoop);
    }

    return () => cancelAnimationFrame(frameId);
  }, [isSessionActive, wsConnected, sendFrame]);

  // Draw overlay landmarks & head pose
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (!isSessionActive || !lastResult || !lastResult.face_detected) return;

    const w = canvas.width;
    const h = canvas.height;

    // Resolve color based on dominant emotion
    const emotionColors = {
      "Neutral": "#3b82f6",   // Blue
      "Happy": "#f59e0b",     // Gold
      "Sad": "#06b6d4",       // Cyan
      "Angry": "#ef4444",     // Red
      "Fear": "#8b5cf6",      // Violet
      "Surprise": "#ec4899",  // Pink
      "Disgust": "#10b981"    // Green
    };
    const activeColor = emotionColors[lastResult.dominant_emotion] || "#3b82f6";

    // 1. Draw Bounding Box (Bounding Box is in normalized coordinates)
    const bbox = lastResult.bbox;
    ctx.strokeStyle = activeColor;
    ctx.lineWidth = 2;
    ctx.shadowBlur = 10;
    ctx.shadowColor = activeColor;
    
    ctx.strokeRect(
      bbox.xmin * w, 
      bbox.ymin * h, 
      (bbox.xmax - bbox.xmin) * w, 
      (bbox.ymax - bbox.ymin) * h
    );
    
    // Draw Emotion label above bounding box
    ctx.fillStyle = activeColor;
    ctx.font = "bold 12px 'Plus Jakarta Sans', sans-serif";
    ctx.shadowBlur = 0;
    ctx.fillText(
      `${lastResult.dominant_emotion} (${Math.round((lastResult.emotions[lastResult.dominant_emotion] || 0) * 100)}%)`,
      bbox.xmin * w,
      (bbox.ymin * h) - 6
    );

    // Helper to draw connecting paths of landmark coordinates
    const drawPath = (points, closePath = false) => {
      if (!points || points.length === 0) return;
      ctx.beginPath();
      ctx.moveTo(points[0].x * w, points[0].y * h);
      for (let i = 1; i < points.length; i++) {
        ctx.lineTo(points[i].x * w, points[i].y * h);
      }
      if (closePath) {
        ctx.closePath();
      }
      ctx.stroke();
    };

    // Draw Face Mesh Components (lips, eyes, nose, outline, eyebrows)
    ctx.lineWidth = 1;
    ctx.shadowBlur = 3;
    ctx.shadowColor = activeColor;
    ctx.strokeStyle = `${activeColor}aa`; // Semi-transparent for mesh lines

    const landmarks = lastResult.landmarks;
    if (landmarks) {
      drawPath(landmarks.outline, true);
      drawPath(landmarks.lips, true);
      drawPath(landmarks.left_eye, true);
      drawPath(landmarks.right_eye, true);
      drawPath(landmarks.left_eyebrow);
      drawPath(landmarks.right_eyebrow);
      drawPath(landmarks.nose);
    }

    // Draw Head Pose Vector
    const pose = lastResult.pose;
    if (pose && pose.axis && pose.axis.start && pose.axis.end) {
      const start = pose.axis.start;
      const end = pose.axis.end;
      
      // Draw 3D axis vector from nose tip
      ctx.beginPath();
      ctx.moveTo(start.x * w, start.y * h);
      ctx.lineTo(end.x * w, end.y * h);
      
      ctx.strokeStyle = "#10b981"; // green line for look vector
      ctx.lineWidth = 4;
      ctx.shadowBlur = 12;
      ctx.shadowColor = "#10b981";
      ctx.stroke();

      // Draw Nose Tip Point
      ctx.beginPath();
      ctx.arc(start.x * w, start.y * h, 4, 0, 2 * Math.PI);
      ctx.fillStyle = "#ffffff";
      ctx.fill();
      ctx.shadowBlur = 0;
    }
  }, [lastResult, isSessionActive]);

  // Extract alerts for UI indicators
  const eyesClosed = lastResult?.metrics?.eyes_closed;
  const yawning = lastResult?.metrics?.yawning;
  const lookingAway = lastResult?.pose?.is_looking_away;

  return (
    <div className="dashboard-card">
      <div className="dashboard-card-header" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', width: '100%' }}>
        <div className="dashboard-card-title">
          <Camera size={20} />
          Real-Time Video Analytics
        </div>
        
        {/* Model Toggle Switches */}
        {isSessionActive && (
          <div style={{ display: 'flex', gap: '8px', background: 'rgba(255,255,255,0.03)', padding: '4px', borderRadius: '8px', border: '1px solid var(--card-border)' }}>
            <button 
              className={`btn`} 
              style={{ 
                padding: '4px 10px', 
                fontSize: '0.75rem', 
                borderRadius: '6px', 
                background: classifierMode === 'landmark' ? 'var(--emotion-color)' : 'transparent',
                color: classifierMode === 'landmark' ? '#fff' : 'var(--text-secondary)'
              }}
              onClick={() => setClassifierMode('landmark')}
            >
              Landmark CPU
            </button>
            <button 
              className={`btn`}
              style={{ 
                padding: '4px 10px', 
                fontSize: '0.75rem', 
                borderRadius: '6px', 
                background: classifierMode === 'cnn' ? 'var(--emotion-color)' : 'transparent',
                color: classifierMode === 'cnn' ? '#fff' : 'var(--text-secondary)'
              }}
              onClick={() => setClassifierMode('cnn')}
            >
              CNN Deep
            </button>
          </div>
        )}
      </div>

      {/* Stream Window */}
      <div className="stream-container">
        {isSessionActive ? (
          <>
            <video 
              ref={videoRef} 
              autoPlay 
              playsInline 
              muted 
              className="webcam-video"
            />
            <canvas 
              ref={canvasRef} 
              width={640} 
              height={480} 
              className="canvas-overlay"
            />

            {/* Warnings Overlay */}
            <div className="warning-overlay">
              {eyesClosed && (
                <div className="alert-pill">
                  <ShieldAlert size={16} />
                  DROWSINESS DETECTED
                </div>
              )}
              {yawning && (
                <div className="alert-pill warning">
                  <AlertTriangle size={16} />
                  YAWN DETECTED
                </div>
              )}
              {lookingAway && (
                <div className="alert-pill warning">
                  <Eye size={16} />
                  USER DISTRACTED (LOOKING AWAY)
                </div>
              )}
            </div>

            {/* In-Video Indicators */}
            <div className="camera-indicators">
              <div className="cam-badge">
                <span className="status-dot online"></span>
                LIVE STREAM
              </div>
              <div className="cam-badge">
                FPS: {lastResult?.fps ? Math.round(lastResult.fps) : 0} | LATENCY: {lastResult?.latency ? Math.round(lastResult.latency * 1000) : 0}ms
              </div>
            </div>
          </>
        ) : (
          <div className="stream-placeholder">
            <CameraOff className="stream-placeholder-icon" />
            <p style={{ fontWeight: 600 }}>Analytics Session Inactive</p>
            <p style={{ fontSize: '0.8rem', opacity: 0.7 }}>Start the session to enable facial recognition pipeline</p>
          </div>
        )}
      </div>

      {/* Controls */}
      <div className="controls-panel">
        {!isSessionActive ? (
          <button className="btn btn-primary" onClick={startSession} style={{ flex: 1, justifyContent: 'center' }}>
            Start Live Analytics
          </button>
        ) : (
          <button className="btn btn-danger" onClick={stopSession} style={{ flex: 1, justifyContent: 'center' }}>
            Stop & Generate Report
          </button>
        )}
      </div>
    </div>
  );
};

export default WebcamStream;
