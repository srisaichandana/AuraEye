import React from 'react';
import { Eye, BookOpen, Cpu, CheckCircle } from 'lucide-react';

const InfoPanel = ({ lastResult, blinkCount, yawnCount, focusIndex }) => {
  const isFaceDetected = lastResult?.face_detected;
  const pose = lastResult?.pose;
  
  // Format pose angles safely
  const formatAngle = (angle) => {
    if (angle === undefined) return "0.0°";
    return `${angle > 0 ? '+' : ''}${angle.toFixed(1)}°`;
  };

  const getPoseStatus = () => {
    if (!isFaceDetected) return { text: "No Target Detected", class: "text-muted" };
    if (pose?.is_looking_away) return { text: "Looking Away (Distracted)", color: "var(--warning)" };
    return { text: "Looking Center (Focused)", color: "var(--success)" };
  };

  const getDrowsinessStatus = () => {
    if (!isFaceDetected) return { text: "No Target Detected", class: "text-muted" };
    if (lastResult?.metrics?.eyes_closed) return { text: "Eyes Closed (Drowsy)", color: "var(--danger)" };
    return { text: "Eyes Open (Active)", color: "var(--success)" };
  };

  const statusPose = getPoseStatus();
  const statusDrowsy = getDrowsinessStatus();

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
            <span className="metric-widget-value" style={{ color: focusIndex > 75 ? 'var(--success)' : focusIndex > 45 ? 'var(--warning)' : 'var(--danger)' }}>
              {Math.round(focusIndex)}%
            </span>
            <span className="metric-widget-status" style={{ color: statusPose.color }}>
              {statusPose.text}
            </span>
          </div>

          <div className="metric-widget">
            <span className="metric-widget-label">Eye State</span>
            <span className="metric-widget-value">
              {blinkCount} <span style={{ fontSize: '0.8rem', fontWeight: 500, color: 'var(--text-secondary)' }}>blinks</span>
            </span>
            <span className="metric-widget-status" style={{ color: statusDrowsy.color }}>
              {statusDrowsy.text}
            </span>
          </div>

          <div className="metric-widget">
            <span className="metric-widget-label">Mouth State</span>
            <span className="metric-widget-value">
              {yawnCount} <span style={{ fontSize: '0.8rem', fontWeight: 500, color: 'var(--text-secondary)' }}>yawns</span>
            </span>
            <span className="metric-widget-status" style={{ color: lastResult?.metrics?.yawning ? 'var(--warning)' : 'var(--success)' }}>
              {lastResult?.metrics?.yawning ? "Yawning Detected" : "Relaxed Mouth"}
            </span>
          </div>

          <div className="metric-widget">
            <span className="metric-widget-label">Head Rotation (3D)</span>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '2px', marginTop: '4px' }}>
              <div style={{ fontSize: '0.75rem', display: 'flex', justifyContent: 'space-between' }}>
                <span style={{ color: 'var(--text-secondary)' }}>Pitch (Up/Down):</span>
                <span style={{ fontFamily: 'monospace', fontWeight: 600 }}>{formatAngle(pose?.pitch)}</span>
              </div>
              <div style={{ fontSize: '0.75rem', display: 'flex', justifyContent: 'space-between' }}>
                <span style={{ color: 'var(--text-secondary)' }}>Yaw (Left/Right):</span>
                <span style={{ fontFamily: 'monospace', fontWeight: 600 }}>{formatAngle(pose?.yaw)}</span>
              </div>
              <div style={{ fontSize: '0.75rem', display: 'flex', justifyContent: 'space-between' }}>
                <span style={{ color: 'var(--text-secondary)' }}>Roll (Tilt):</span>
                <span style={{ fontFamily: 'monospace', fontWeight: 600 }}>{formatAngle(pose?.roll)}</span>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* 2. Technical Stack and Portfolio Panel */}
      <div className="dashboard-card">
        <div className="dashboard-card-title">
          <Cpu size={20} />
          Technical Infrastructure
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: '12px', fontSize: '0.8rem' }}>
          <div className="info-row">
            <span className="info-label">Architecture</span>
            <span className="info-value">Edge Biometrics & Cloud WebSockets</span>
          </div>
          <div className="info-row">
            <span className="info-label">Face Mesh Pipeline</span>
            <span className="info-value">MediaPipe FaceMesh (468 3D Landmarks)</span>
          </div>
          <div className="info-row">
            <span className="info-label">Deep Learning Model</span>
            <span className="info-value">TensorFlow Keras CNN (trained on FER2013)</span>
          </div>
          <div className="info-row">
            <span className="info-label">Lightweight Classifier</span>
            <span className="info-value">Scikit-Learn MLP (on Normalized Ratios)</span>
          </div>
          <div className="info-row">
            <span className="info-label">Backend Streamer</span>
            <span className="info-value">FastAPI + Asyncio WebSockets (10+ FPS)</span>
          </div>
        </div>
      </div>

      {/* 3. Contributions Overview (Interview Helper) */}
      <div className="dashboard-card" style={{ border: '1px dashed var(--emotion-color)' }}>
        <div className="dashboard-card-title">
          <BookOpen size={20} style={{ color: 'var(--emotion-color)' }} />
          Portfolio & Project Pitch
        </div>
        
        <div style={{ display: 'flex', flexDirection: 'column', gap: '8px', fontSize: '0.85rem' }}>
          <div style={{ display: 'flex', gap: '8px', alignItems: 'flex-start' }}>
            <CheckCircle size={14} style={{ color: 'var(--emotion-color)', marginTop: '3px', flexShrink: 0 }} />
            <p style={{ color: 'var(--text-secondary)' }}>
              <strong>Contributions</strong>: Designed the full-stack architecture, optimized the real-time WebSocket frames throughput, and implemented the geometry calculations for scale-invariant face ratio classification.
            </p>
          </div>
          <div style={{ display: 'flex', gap: '8px', alignItems: 'flex-start' }}>
            <CheckCircle size={14} style={{ color: 'var(--emotion-color)', marginTop: '3px', flexShrink: 0 }} />
            <p style={{ color: 'var(--text-secondary)' }}>
              <strong>Interview Pitch Idea</strong>: Highlight the dual-classifier fallback system. It addresses CPU bottlenecks on edge hardware while maintaining robust fallback accuracy when TensorFlow weights are not loaded.
            </p>
          </div>
        </div>
      </div>

    </div>
  );
};

export default InfoPanel;
