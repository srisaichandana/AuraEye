import React from 'react';
import { X, Download, Award, Clock, Heart, Eye, FileSpreadsheet } from 'lucide-react';

const EMOTIONS_ORDER = ['Neutral', 'Happy', 'Sad', 'Angry', 'Fear', 'Surprise', 'Disgust'];

const EMOTION_COLORS = {
  Neutral: '#3b82f6',
  Happy: '#f59e0b',
  Sad: '#06b6d4',
  Angry: '#ef4444',
  Fear: '#8b5cf6',
  Surprise: '#ec4899',
  Disgust: '#10b981',
};

const formatTime = (seconds) => {
  const mins = Math.floor(seconds / 60);
  const secs = seconds % 60;
  return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
};

const SessionReport = ({
  isOpen,
  onClose,
  sessionSamples,
  eventLog,
  blinkCount,
  yawnCount,
  sessionTime,
  focusIndex,
  totalFramesProcessed,
  detectedFramesCount,
  engineMode,
}) => {
  if (!isOpen) return null;

  const faceDetectionRate =
    totalFramesProcessed > 0 ? (detectedFramesCount / totalFramesProcessed) * 100 : 0;

  const emotionCounts = {
    Neutral: 0,
    Happy: 0,
    Sad: 0,
    Angry: 0,
    Fear: 0,
    Surprise: 0,
    Disgust: 0,
  };

  const detectedSamples = sessionSamples.filter((s) => s.face_detected);
  detectedSamples.forEach((sample) => {
    if (sample.dominant_emotion) {
      emotionCounts[sample.dominant_emotion] = (emotionCounts[sample.dominant_emotion] || 0) + 1;
    }
  });

  let topEmotion = 'Neutral';
  let topCount = 0;
  EMOTIONS_ORDER.forEach((emo) => {
    if (emotionCounts[emo] > topCount) {
      topCount = emotionCounts[emo];
      topEmotion = emo;
    }
  });

  const topEmotionPercentage =
    detectedSamples.length > 0 ? (topCount / detectedSamples.length) * 100 : 0;

  const displayEvents = eventLog.slice(-10).reverse();

  const triggerDownload = (content, mimeType, filename) => {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = filename;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    URL.revokeObjectURL(url);
  };

  const handleDownloadJson = () => {
    const reportData = {
      session_summary: {
        engine: engineMode,
        duration_seconds: sessionTime,
        focus_index_percent: Math.round(focusIndex),
        dominant_emotion: topEmotion,
        dominant_emotion_percentage: Math.round(topEmotionPercentage),
        blinks: blinkCount,
        blink_rate_bpm: sessionTime > 0 ? Math.round((blinkCount / sessionTime) * 60) : 0,
        yawns: yawnCount,
        total_frames_processed: totalFramesProcessed,
        face_detection_accuracy_percent: Math.round(faceDetectionRate),
      },
      emotion_distribution: emotionCounts,
      events: eventLog,
      timeline_samples: sessionSamples.map((s) => ({
        elapsed_seconds: s.elapsedSeconds,
        time_label: s.timeLabel,
        face_detected: s.face_detected,
        dominant_emotion: s.dominant_emotion,
        focus_status: s.pose?.is_looking_away ? 'distracted' : 'focused',
        ear: s.metrics?.ear,
        mor: s.metrics?.mor,
        pitch: s.pose?.pitch,
        yaw: s.pose?.yaw,
      })),
    };

    triggerDownload(
      JSON.stringify(reportData, null, 2),
      'application/json;charset=utf-8',
      `AuraEye_Report_${new Date().toISOString().slice(0, 10)}.json`
    );
  };

  const handleDownloadCsv = () => {
    const header = [
      'elapsed_seconds',
      'time_label',
      'face_detected',
      'dominant_emotion',
      'focus_status',
      'ear',
      'mor',
      'pitch',
      'yaw',
    ].join(',');
    const rows = sessionSamples.map((s) =>
      [
        s.elapsedSeconds ?? 0,
        s.timeLabel ?? '00:00',
        Boolean(s.face_detected),
        s.dominant_emotion ?? '',
        s.pose?.is_looking_away ? 'distracted' : 'focused',
        s.metrics?.ear?.toFixed(3) ?? '',
        s.metrics?.mor?.toFixed(3) ?? '',
        s.pose?.pitch?.toFixed(2) ?? '',
        s.pose?.yaw?.toFixed(2) ?? '',
      ].join(',')
    );
    triggerDownload(
      [header, ...rows].join('\n'),
      'text/csv;charset=utf-8',
      `AuraEye_Timeline_${new Date().toISOString().slice(0, 10)}.csv`
    );
  };

  return (
    <div className="modal-backdrop">
      <div className="modal-content">
        <div className="modal-header">
          <h2 className="modal-title" style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Award style={{ color: 'var(--emotion-color)' }} />
            Session Analytics Report
          </h2>
          <button className="modal-close" onClick={onClose} aria-label="Close report">
            <X size={20} />
          </button>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem' }}>
            Full-session summary of facial expressions, sentiment trends, and attentiveness metrics.
          </p>

          {/* 3-Column Stats Grid */}
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '12px' }}>
            <div
              style={{
                background: 'rgba(255,255,255,0.02)',
                border: '1px solid var(--card-border)',
                borderRadius: '12px',
                padding: '16px',
                textAlign: 'center',
              }}
            >
              <Clock size={20} style={{ color: 'var(--text-secondary)', marginBottom: '8px' }} />
              <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', fontWeight: 600 }}>
                DURATION
              </div>
              <div style={{ fontSize: '1.2rem', fontWeight: 800, marginTop: '4px' }}>
                {formatTime(sessionTime)}
              </div>
            </div>

            <div
              style={{
                background: 'rgba(255,255,255,0.02)',
                border: '1px solid var(--card-border)',
                borderRadius: '12px',
                padding: '16px',
                textAlign: 'center',
              }}
            >
              <Heart size={20} style={{ color: 'var(--color-happy)', marginBottom: '8px' }} />
              <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', fontWeight: 600 }}>
                DOMINANT MOOD
              </div>
              <div
                style={{
                  fontSize: '1.2rem',
                  fontWeight: 800,
                  marginTop: '4px',
                  color: 'var(--emotion-color)',
                }}
              >
                {topEmotion}
              </div>
              <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                {Math.round(topEmotionPercentage)}% of session
              </div>
            </div>

            <div
              style={{
                background: 'rgba(255,255,255,0.02)',
                border: '1px solid var(--card-border)',
                borderRadius: '12px',
                padding: '16px',
                textAlign: 'center',
              }}
            >
              <Eye size={20} style={{ color: 'var(--success)', marginBottom: '8px' }} />
              <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', fontWeight: 600 }}>
                ATTENTION RATE
              </div>
              <div
                style={{
                  fontSize: '1.2rem',
                  fontWeight: 800,
                  marginTop: '4px',
                  color: 'var(--success)',
                }}
              >
                {Math.round(focusIndex)}%
              </div>
            </div>
          </div>

          {/* Emotion Distribution Breakdown */}
          {detectedSamples.length > 0 && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
              <h4 style={{ fontFamily: 'var(--font-heading)', fontSize: '0.95rem' }}>
                Emotion Distribution
              </h4>
              <div style={{ display: 'flex', height: '10px', borderRadius: '6px', overflow: 'hidden', background: 'rgba(255,255,255,0.04)' }}>
                {EMOTIONS_ORDER.map((emo) => {
                  const pct = (emotionCounts[emo] / detectedSamples.length) * 100;
                  if (pct <= 0) return null;
                  return (
                    <div
                      key={emo}
                      title={`${emo}: ${Math.round(pct)}%`}
                      style={{
                        width: `${pct}%`,
                        background: EMOTION_COLORS[emo],
                      }}
                    />
                  );
                })}
              </div>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '10px', fontSize: '0.75rem', color: 'var(--text-secondary)' }}>
                {EMOTIONS_ORDER.filter((emo) => emotionCounts[emo] > 0).map((emo) => (
                  <span key={emo} style={{ display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
                    <span style={{ width: '8px', height: '8px', borderRadius: '50%', background: EMOTION_COLORS[emo] }} />
                    {emo}: {Math.round((emotionCounts[emo] / detectedSamples.length) * 100)}%
                  </span>
                ))}
              </div>
            </div>
          )}

          {/* Detailed metrics table */}
          <div style={{ border: '1px solid var(--card-border)', borderRadius: '12px', overflow: 'hidden' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.85rem' }}>
              <tbody>
                <tr style={{ background: 'rgba(255,255,255,0.02)', borderBottom: '1px solid var(--card-border)' }}>
                  <td style={{ padding: '10px 16px', color: 'var(--text-secondary)' }}>Frames Analyzed</td>
                  <td style={{ padding: '10px 16px', fontWeight: 600, textAlign: 'right' }}>
                    {totalFramesProcessed} ({sessionSamples.length} timeline samples)
                  </td>
                </tr>
                <tr style={{ borderBottom: '1px solid var(--card-border)' }}>
                  <td style={{ padding: '10px 16px', color: 'var(--text-secondary)' }}>Blink Count</td>
                  <td style={{ padding: '10px 16px', fontWeight: 600, textAlign: 'right' }}>
                    {blinkCount}{' '}
                    {sessionTime > 0 ? `(${Math.round((blinkCount / sessionTime) * 60)}/min)` : ''}
                  </td>
                </tr>
                <tr style={{ background: 'rgba(255,255,255,0.02)', borderBottom: '1px solid var(--card-border)' }}>
                  <td style={{ padding: '10px 16px', color: 'var(--text-secondary)' }}>Yawn Count</td>
                  <td style={{ padding: '10px 16px', fontWeight: 600, textAlign: 'right' }}>{yawnCount}</td>
                </tr>
                <tr>
                  <td style={{ padding: '10px 16px', color: 'var(--text-secondary)' }}>Face Tracking Rate</td>
                  <td style={{ padding: '10px 16px', fontWeight: 600, textAlign: 'right' }}>
                    {Math.round(faceDetectionRate)}%
                  </td>
                </tr>
              </tbody>
            </table>
          </div>

          {/* Timeline Events Log */}
          <div>
            <h4 style={{ fontFamily: 'var(--font-heading)', fontSize: '0.95rem', marginBottom: '8px' }}>
              Log Alerts Timeline
            </h4>
            <div
              style={{
                background: 'rgba(0,0,0,0.15)',
                borderRadius: '12px',
                padding: '12px 16px',
                border: '1px solid var(--card-border)',
                display: 'flex',
                flexDirection: 'column',
                gap: '8px',
                maxHeight: '150px',
                overflowY: 'auto',
              }}
            >
              {displayEvents.length > 0 ? (
                displayEvents.map((evt, idx) => (
                  <div
                    key={`${evt.time}-${idx}`}
                    style={{
                      display: 'flex',
                      gap: '8px',
                      fontSize: '0.8rem',
                      borderBottom:
                        idx < displayEvents.length - 1 ? '1px solid rgba(255,255,255,0.04)' : 'none',
                      paddingBottom: '4px',
                    }}
                  >
                    <span style={{ color: 'var(--emotion-color)', fontWeight: 700, fontFamily: 'monospace' }}>
                      [{evt.time}]
                    </span>
                    <span style={{ color: evt.type === 'drowsy' ? 'var(--danger)' : 'var(--warning)' }}>
                      {evt.text}
                    </span>
                  </div>
                ))
              ) : (
                <div style={{ textAlign: 'center', color: 'var(--text-muted)', fontSize: '0.8rem', padding: '12px' }}>
                  Perfect attention! No drowsiness or distraction warnings triggered.
                </div>
              )}
            </div>
          </div>
        </div>

        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            gap: '10px',
            borderTop: '1px solid var(--card-border)',
            paddingTop: '20px',
            marginTop: '8px',
          }}
        >
          <button className="btn btn-secondary" onClick={onClose} style={{ flex: 1, justifyContent: 'center' }}>
            Back to Dashboard
          </button>
          <button className="btn btn-secondary" onClick={handleDownloadCsv} style={{ justifyContent: 'center' }}>
            <FileSpreadsheet size={18} />
            CSV
          </button>
          <button className="btn btn-primary" onClick={handleDownloadJson} style={{ flex: 1, justifyContent: 'center' }}>
            <Download size={18} />
            Download JSON
          </button>
        </div>
      </div>
    </div>
  );
};

export default SessionReport;
