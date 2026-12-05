import React from 'react';
import { Eye, Activity, Cpu, AlertCircle } from 'lucide-react';

const InfoPanel = ({
  lastResult,
  blinkCount,
  yawnCount,
  focusIndex,
  sessionTime,
  engineMode,
  classifierMode,
  eventLog,
  isCalibrated,
}) => {
  const isFaceDetected = lastResult?.face_detected;
  const pose = lastResult?.pose;
  const blinkRateBpm = sessionTime >= 5 ? Math.round((blinkCount / sessionTime) * 60) : null;

  const formatAngle = (angle) => {
    if (angle === undefined || angle === null) return '0.0°';
    return `${angle > 0 ? '+' : ''}${angle.toFixed(1)}°`;
  };

  const getPoseStatus = () => {
    if (!isFaceDetected) return { text: 'No Target Detected', color: 'var(--text-muted)' };
    if (pose?.is_looking_away) return { text: 'Looking Away (Distracted)', color: 'var(--warning)' };
    return { text: 'Looking Center (Focused)', color: 'var(--success)' };
  };

  const getDrowsinessStatus = () => {
    if (!isFaceDetected) return { text: 'No Target Detected', color: 'var(--text-muted)' };
    if (lastResult?.metrics?.drowsy) return { text: 'Sustained Closure (Drowsy)', color: 'var(--danger)' };
    if (lastResult?.metrics?.eyes_closed) return { text: 'Blink in Progress', color: 'var(--warning)' };
    return { text: 'Eyes Open (Active)', color: 'var(--success)' };
  };

  const statusPose = getPoseStatus();
  const statusDrowsy = getDrowsinessStatus();
  const recentEvents = eventLog.slice(-5).reverse();

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
      {/* 1. Real-Time Attention Metrics */}
      <div className="dashboard-card">
        <div className="dashboard-card-title">
          <Eye size={20} />
          Biometric Engagement Indicators
        </div>

        <div className="attention-grid">
          <div className="metric-widget">
            <span className="metric-widget-label">Attention Score</span>
            <span
              className="metric-widget-value"
              style={{
                color:
                  focusIndex > 75
                    ? 'var(--success)'
                    : focusIndex > 45
                    ? 'var(--warning)'
                    : 'var(--danger)',
              }}
            >
              {Math.round(focusIndex)}%
            </span>
            <span className="metric-widget-status" style={{ color: statusPose.color }}>
              {statusPose.text}
            </span>
          </div>

          <div className="metric-widget">
            <span className="metric-widget-label">Eye State</span>
            <span className="metric-widget-value">
              {blinkCount}{' '}
              <span style={{ fontSize: '0.8rem', fontWeight: 500, color: 'var(--text-secondary)' }}>
                blinks {blinkRateBpm !== null ? `(${blinkRateBpm}/min)` : ''}
              </span>
            </span>
            <span className="metric-widget-status" style={{ color: statusDrowsy.color }}>
              {statusDrowsy.text}
            </span>
          </div>

          <div className="metric-widget">
            <span className="metric-widget-label">Mouth State</span>
            <span className="metric-widget-value">
              {yawnCount}{' '}
              <span style={{ fontSize: '0.8rem', fontWeight: 500, color: 'var(--text-secondary)' }}>
                yawns
              </span>
            </span>
            <span
              className="metric-widget-status"
              style={{ color: lastResult?.metrics?.yawning ? 'var(--warning)' : 'var(--success)' }}
            >
              {lastResult?.metrics?.yawning ? 'Yawning Detected' : 'Relaxed Mouth'}
            </span>
          </div>

          <div className="metric-widget">
            <span className="metric-widget-label">
              Head Rotation (3D){isCalibrated ? ' • Calibrated' : ''}
            </span>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '2px', marginTop: '4px' }}>
              <div style={{ fontSize: '0.75rem', display: 'flex', justifyContent: 'space-between' }}>
                <span style={{ color: 'var(--text-secondary)' }}>Pitch (Up/Down):</span>
                <span style={{ fontFamily: 'monospace', fontWeight: 600 }}>
                  {formatAngle(pose?.pitch)}
                </span>
              </div>
              <div style={{ fontSize: '0.75rem', display: 'flex', justifyContent: 'space-between' }}>
                <span style={{ color: 'var(--text-secondary)' }}>Yaw (Left/Right):</span>
                <span style={{ fontFamily: 'monospace', fontWeight: 600 }}>
                  {formatAngle(pose?.yaw)}
                </span>
              </div>
              <div style={{ fontSize: '0.75rem', display: 'flex', justifyContent: 'space-between' }}>
                <span style={{ color: 'var(--text-secondary)' }}>Roll (Tilt):</span>
                <span style={{ fontFamily: 'monospace', fontWeight: 600 }}>
                  {formatAngle(pose?.roll)}
                </span>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* 2. Live Attention Events Log */}
      <div className="dashboard-card">
        <div className="dashboard-card-title">
          <Activity size={20} />
          Live Attention Event Stream
        </div>

        <div
          style={{
            display: 'flex',
            flexDirection: 'column',
            gap: '8px',
            fontSize: '0.82rem',
            minHeight: '90px',
          }}
        >
          {recentEvents.length > 0 ? (
            recentEvents.map((evt, idx) => (
              <div
                key={`${evt.time}-${evt.type}-${idx}`}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: '8px',
                  padding: '6px 10px',
                  borderRadius: '8px',
                  background: 'rgba(255,255,255,0.02)',
                  border: '1px solid var(--card-border)',
                }}
              >
                <AlertCircle
                  size={14}
                  style={{
                    color: evt.type === 'drowsy' ? 'var(--danger)' : 'var(--warning)',
                    flexShrink: 0,
                  }}
                />
                <span style={{ color: 'var(--emotion-color)', fontWeight: 700, fontFamily: 'monospace' }}>
                  [{evt.time}]
                </span>
                <span style={{ color: 'var(--text-primary)' }}>{evt.text}</span>
              </div>
            ))
          ) : (
            <div style={{ color: 'var(--text-muted)', fontSize: '0.82rem', padding: '12px 0' }}>
              No drowsiness, yawn, or look-away alerts recorded yet.
            </div>
          )}
        </div>
      </div>

      {/* 3. Runtime Pipeline Specs */}
      <div className="dashboard-card">
        <div className="dashboard-card-title">
          <Cpu size={20} />
          Active Pipeline Telemetry
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: '8px', fontSize: '0.8rem' }}>
          <div className="info-row">
            <span className="info-label">Execution Engine</span>
            <span className="info-value">
              {engineMode === 'edge'
                ? 'Browser Edge AI (WebAssembly / WebGL)'
                : 'Cloud FastAPI Pipeline (WebSocket / REST)'}
            </span>
          </div>
          <div className="info-row">
            <span className="info-label">Face Mesh Pipeline</span>
            <span className="info-value">MediaPipe FaceLandmarker (478 3D Landmarks)</span>
          </div>
          <div className="info-row">
            <span className="info-label">Emotion Classifier</span>
            <span className="info-value">
              {engineMode === 'edge'
                ? '52-Blendshape Calibrated Inference'
                : classifierMode === 'cnn'
                ? 'TensorFlow Keras CNN (FER2013)'
                : 'Blendshape + Scikit-Learn MLP Ensemble'}
            </span>
          </div>
          <div className="info-row">
            <span className="info-label">Privacy Guarantee</span>
            <span className="info-value">
              {engineMode === 'edge'
                ? 'On-Device (Frames Never Leave Browser)'
                : 'Ephemeral Frame Analysis (No Storage)'}
            </span>
          </div>
        </div>
      </div>
    </div>
  );
};

export default InfoPanel;
