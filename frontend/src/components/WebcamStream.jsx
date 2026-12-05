import React, { useRef, useEffect, useState } from 'react';
import {
  Camera,
  CameraOff,
  AlertTriangle,
  Eye,
  ShieldAlert,
  Crosshair,
  Grid,
  Cpu,
  Cloud,
} from 'lucide-react';
import { getEdgeLandmarker, EdgeSessionAnalyzer } from '../utils/edgeAnalyzer';

const EMOTION_COLORS = {
  Neutral: '#3b82f6',
  Happy: '#f59e0b',
  Sad: '#06b6d4',
  Angry: '#ef4444',
  Fear: '#8b5cf6',
  Surprise: '#ec4899',
  Disgust: '#10b981',
};

const WebcamStream = ({
  engineMode,
  setEngineMode,
  wsConnected,
  sendFrame,
  onEdgeResult,
  lastResult,
  isSessionActive,
  startSession,
  stopSession,
  classifierMode,
  setClassifierMode,
  isCalibrated,
  onCalibrateChange,
}) => {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const edgeAnalyzerRef = useRef(new EdgeSessionAnalyzer());
  const offscreenCanvasRef = useRef(null);

  const [cameraError, setCameraError] = useState(null);
  const [edgeStatus, setEdgeStatus] = useState('idle'); // idle | loading | ready | error
  const [showMesh, setShowMesh] = useState(true);

  // Initialize & safely clean up webcam stream
  useEffect(() => {
    let cancelled = false;

    const stopCurrentStream = () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
        streamRef.current = null;
      }
      if (videoRef.current) {
        videoRef.current.srcObject = null;
      }
    };

    if (!isSessionActive) {
      stopCurrentStream();
      setCameraError(null);
      return;
    }

    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError('Webcam API is unavailable in this browser or non-HTTPS context.');
      return;
    }

    navigator.mediaDevices
      .getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
        audio: false,
      })
      .then((mediaStream) => {
        if (cancelled) {
          mediaStream.getTracks().forEach((track) => track.stop());
          return;
        }
        streamRef.current = mediaStream;
        if (videoRef.current) {
          videoRef.current.srcObject = mediaStream;
        }
        setCameraError(null);
      })
      .catch((err) => {
        if (!cancelled) {
          setCameraError(err?.message || 'Unable to access webcam. Check browser permissions.');
        }
      });

    return () => {
      cancelled = true;
      stopCurrentStream();
    };
  }, [isSessionActive]);

  // Browser Edge AI processing loop
  useEffect(() => {
    if (!isSessionActive || engineMode !== 'edge') {
      if (engineMode !== 'edge') setEdgeStatus('idle');
      return;
    }

    let cancelled = false;
    let rafId = null;
    let lastVideoTime = -1;
    edgeAnalyzerRef.current.reset();
    onCalibrateChange(false);
    edgeAnalyzerRef.current.clearCalibration();

    const runEdgeLoop = async () => {
      setEdgeStatus('loading');
      try {
        const landmarker = await getEdgeLandmarker();
        if (cancelled) return;
        setEdgeStatus('ready');

        const step = () => {
          if (cancelled) return;
          const video = videoRef.current;
          if (video && video.readyState >= 2 && video.currentTime !== lastVideoTime) {
            lastVideoTime = video.currentTime;
            try {
              const result = edgeAnalyzerRef.current.analyzeVideoFrame(
                landmarker,
                video,
                performance.now()
              );
              onEdgeResult(result);
            } catch (err) {
              console.error('Edge inference frame error:', err);
            }
          }
          rafId = requestAnimationFrame(step);
        };
        rafId = requestAnimationFrame(step);
      } catch (err) {
        if (!cancelled) {
          console.error('Failed to initialize MediaPipe Edge AI:', err);
          setEdgeStatus('error');
        }
      }
    };

    runEdgeLoop();

    return () => {
      cancelled = true;
      if (rafId !== null) cancelAnimationFrame(rafId);
    };
  }, [isSessionActive, engineMode, onEdgeResult, onCalibrateChange]);

  // Cloud pipeline frame sender loop (~12 FPS)
  useEffect(() => {
    if (!isSessionActive || engineMode !== 'cloud' || !wsConnected) return;

    let cancelled = false;
    let timerId = null;
    let rafId = null;

    if (!offscreenCanvasRef.current) {
      const c = document.createElement('canvas');
      c.width = 320;
      c.height = 240;
      offscreenCanvasRef.current = c;
    }

    const sendLoop = () => {
      if (cancelled) return;
      const video = videoRef.current;
      if (video && video.readyState >= 2) {
        const offscreen = offscreenCanvasRef.current;
        const ctx = offscreen.getContext('2d');
        ctx.drawImage(video, 0, 0, offscreen.width, offscreen.height);
        const dataUrl = offscreen.toDataURL('image/jpeg', 0.6);
        sendFrame(dataUrl);
      }
      timerId = setTimeout(() => {
        if (!cancelled) {
          rafId = requestAnimationFrame(sendLoop);
        }
      }, 80);
    };

    rafId = requestAnimationFrame(sendLoop);

    return () => {
      cancelled = true;
      if (timerId !== null) clearTimeout(timerId);
      if (rafId !== null) cancelAnimationFrame(rafId);
    };
  }, [isSessionActive, engineMode, wsConnected, sendFrame]);

  // Draw mirrored overlay landmarks, readable bounding box label, and head pose vector
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (!isSessionActive || !lastResult || !lastResult.face_detected) return;

    const w = canvas.width;
    const h = canvas.height;
    const mirrorX = (normX) => (1 - normX) * w;
    const activeColor = EMOTION_COLORS[lastResult.dominant_emotion] || '#3b82f6';

    // 1. Bounding box (mirrored horizontally to align with mirrored video)
    const bbox = lastResult.bbox;
    if (bbox) {
      const boxLeft = mirrorX(bbox.xmax);
      const boxRight = mirrorX(bbox.xmin);
      const boxTop = bbox.ymin * h;
      const boxWidth = boxRight - boxLeft;
      const boxHeight = (bbox.ymax - bbox.ymin) * h;

      ctx.strokeStyle = activeColor;
      ctx.lineWidth = 2;
      ctx.shadowBlur = 10;
      ctx.shadowColor = activeColor;
      ctx.strokeRect(boxLeft, boxTop, boxWidth, boxHeight);

      // Readable left-to-right emotion label above box
      ctx.fillStyle = activeColor;
      ctx.font = "bold 13px 'Plus Jakarta Sans', sans-serif";
      ctx.shadowBlur = 0;
      const confidence = Math.round((lastResult.emotions?.[lastResult.dominant_emotion] || 0) * 100);
      ctx.fillText(
        `${lastResult.dominant_emotion} (${confidence}%)`,
        boxLeft,
        Math.max(16, boxTop - 7)
      );
    }

    // 2. Face mesh landmarks
    const drawPath = (points, closePath = false) => {
      if (!points || points.length === 0) return;
      ctx.beginPath();
      ctx.moveTo(mirrorX(points[0].x), points[0].y * h);
      for (let i = 1; i < points.length; i++) {
        ctx.lineTo(mirrorX(points[i].x), points[i].y * h);
      }
      if (closePath) ctx.closePath();
      ctx.stroke();
    };

    if (showMesh && lastResult.landmarks) {
      ctx.lineWidth = 1;
      ctx.shadowBlur = 3;
      ctx.shadowColor = activeColor;
      ctx.strokeStyle = `${activeColor}aa`;

      drawPath(lastResult.landmarks.outline, true);
      drawPath(lastResult.landmarks.lips, true);
      drawPath(lastResult.landmarks.left_eye, true);
      drawPath(lastResult.landmarks.right_eye, true);
      drawPath(lastResult.landmarks.left_eyebrow);
      drawPath(lastResult.landmarks.right_eyebrow);
      drawPath(lastResult.landmarks.nose);
    }

    // 3. 3D Head Pose Vector
    const pose = lastResult.pose;
    if (pose?.axis?.start && pose?.axis?.end) {
      const start = pose.axis.start;
      const end = pose.axis.end;

      ctx.beginPath();
      ctx.moveTo(mirrorX(start.x), start.y * h);
      ctx.lineTo(mirrorX(end.x), end.y * h);

      ctx.strokeStyle = '#10b981';
      ctx.lineWidth = 4;
      ctx.shadowBlur = 12;
      ctx.shadowColor = '#10b981';
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(mirrorX(start.x), start.y * h, 4, 0, 2 * Math.PI);
      ctx.fillStyle = '#ffffff';
      ctx.fill();
      ctx.shadowBlur = 0;
    }
  }, [lastResult, isSessionActive, showMesh]);

  const handleCalibrate = () => {
    if (isCalibrated) {
      edgeAnalyzerRef.current.clearCalibration();
      onCalibrateChange(false);
    } else {
      edgeAnalyzerRef.current.calibrateNeutral();
      onCalibrateChange(true);
    }
  };

  const isDrowsy = lastResult?.metrics?.drowsy;
  const yawning = lastResult?.metrics?.yawning;
  const lookingAway = lastResult?.pose?.is_looking_away;

  return (
    <div className="dashboard-card">
      <div
        className="dashboard-card-header"
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          justifyContent: 'space-between',
          alignItems: 'center',
          gap: '12px',
          width: '100%',
        }}
      >
        <div className="dashboard-card-title">
          <Camera size={20} />
          Real-Time Video Analytics
        </div>

        <div className="toolbar-group">
          {/* Engine Mode Switcher */}
          <div className="segmented-control" title="Select AI inference engine">
            <button
              type="button"
              className={`seg-btn ${engineMode === 'edge' ? 'active' : ''}`}
              onClick={() => setEngineMode('edge')}
            >
              <Cpu size={13} />
              Edge AI
            </button>
            <button
              type="button"
              className={`seg-btn ${engineMode === 'cloud' ? 'active' : ''}`}
              onClick={() => setEngineMode('cloud')}
            >
              <Cloud size={13} />
              Cloud API
            </button>
          </div>

          {/* Cloud Classifier Toggle */}
          {isSessionActive && engineMode === 'cloud' && (
            <div className="segmented-control">
              <button
                type="button"
                className={`seg-btn ${classifierMode === 'landmark' ? 'active' : ''}`}
                onClick={() => setClassifierMode('landmark')}
              >
                Landmark
              </button>
              <button
                type="button"
                className={`seg-btn ${classifierMode === 'cnn' ? 'active' : ''}`}
                onClick={() => setClassifierMode('cnn')}
              >
                CNN Deep
              </button>
            </div>
          )}

          {/* Overlay Mesh & Pose Calibration */}
          {isSessionActive && (
            <div className="segmented-control">
              <button
                type="button"
                className={`seg-btn ${showMesh ? 'active' : ''}`}
                onClick={() => setShowMesh((v) => !v)}
                title="Toggle face mesh overlay"
              >
                <Grid size={13} />
                Mesh
              </button>
              {engineMode === 'edge' && (
                <button
                  type="button"
                  className={`seg-btn ${isCalibrated ? 'active' : ''}`}
                  onClick={handleCalibrate}
                  title="Set current sitting posture as neutral 0° reference"
                >
                  <Crosshair size={13} />
                  {isCalibrated ? 'Calibrated' : 'Calibrate'}
                </button>
              )}
            </div>
          )}
        </div>
      </div>

      {cameraError && (
        <div className="error-banner">
          <AlertTriangle size={16} style={{ flexShrink: 0 }} />
          <span>{cameraError}</span>
        </div>
      )}

      {engineMode === 'edge' && edgeStatus === 'error' && (
        <div className="error-banner">
          <AlertTriangle size={16} style={{ flexShrink: 0 }} />
          <span>Could not load Browser Edge AI model. Try switching to Cloud API mode.</span>
        </div>
      )}

      {/* Stream Window */}
      <div className="stream-container">
        {isSessionActive ? (
          <>
            <video ref={videoRef} autoPlay playsInline muted className="webcam-video" />
            <canvas ref={canvasRef} width={640} height={480} className="canvas-overlay" />

            {/* Warnings Overlay */}
            <div className="warning-overlay">
              {isDrowsy && (
                <div className="alert-pill">
                  <ShieldAlert size={16} />
                  DROWSINESS DETECTED (SUSTAINED CLOSURE)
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
                {engineMode === 'edge'
                  ? edgeStatus === 'loading'
                    ? 'LOADING EDGE MODEL...'
                    : 'EDGE AI LIVE'
                  : wsConnected
                  ? 'CLOUD STREAM'
                  : 'CONNECTING...'}
              </div>
              <div className="cam-badge">
                FPS: {lastResult?.fps ? Math.round(lastResult.fps) : 0} | LATENCY:{' '}
                {lastResult?.latency ? Math.round(lastResult.latency * 1000) : 0}ms
              </div>
            </div>
          </>
        ) : (
          <div className="stream-placeholder">
            <CameraOff className="stream-placeholder-icon" />
            <p style={{ fontWeight: 600 }}>Analytics Session Inactive</p>
            <p style={{ fontSize: '0.8rem', opacity: 0.7 }}>
              Start the session to enable real-time facial &amp; attention analytics
            </p>
          </div>
        )}
      </div>

      {/* Controls */}
      <div className="controls-panel">
        {!isSessionActive ? (
          <button
            className="btn btn-primary"
            onClick={startSession}
            style={{ flex: 1, justifyContent: 'center' }}
          >
            Start Live Analytics
          </button>
        ) : (
          <button
            className="btn btn-danger"
            onClick={stopSession}
            style={{ flex: 1, justifyContent: 'center' }}
          >
            Stop &amp; Generate Report
          </button>
        )}
      </div>
    </div>
  );
};

export default WebcamStream;
