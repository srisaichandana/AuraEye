import React from 'react';
import { X, Download, Award, Clock, Heart, Eye } from 'lucide-react';

const SessionReport = ({ 
  isOpen, 
  onClose, 
  history, 
  blinkCount, 
  yawnCount, 
  sessionTime, 
  focusIndex 
}) => {
  if (!isOpen) return null;

  // Process session analytics
  const totalFrames = history.length;
  const detectedFrames = history.filter(f => f.face_detected);
  const faceDetectionRate = totalFrames > 0 ? (detectedFrames.length / totalFrames) * 100 : 0;

  // Emotion Distribution calculation
  const emotionCounts = {
    "Neutral": 0, "Happy": 0, "Sad": 0, "Angry": 0, "Fear": 0, "Surprise": 0, "Disgust": 0
  };

  detectedFrames.forEach(frame => {
    if (frame.dominant_emotion) {
      emotionCounts[frame.dominant_emotion] = (emotionCounts[frame.dominant_emotion] || 0) + 1;
    }
  });

  // Dominant emotion in session
  let topEmotion = "Neutral";
  let topCount = -1;
  Object.keys(emotionCounts).forEach(emo => {
    if (emotionCounts[emo] > topCount) {
      topCount = emotionCounts[emo];
      topEmotion = emo;
    }
  });
  
  const topEmotionPercentage = detectedFrames.length > 0 ? (topCount / detectedFrames.length) * 100 : 0;

  // Compile timeline events
  const timelineEvents = [];
  history.forEach((frame, idx) => {
    if (!frame.face_detected) return;
    
    const timestamp = `${Math.floor(idx / 10)}s`; // Assuming ~10 frames per second
    
    if (frame.metrics?.eyes_closed) {
      // Avoid duplicate consecutive logs
      if (timelineEvents.length === 0 || timelineEvents[timelineEvents.length - 1].type !== "drowsy") {
        timelineEvents.push({ time: timestamp, text: "Drowsiness Alert: Eyes Closed", type: "drowsy" });
      }
    }
    if (frame.metrics?.yawning) {
      if (timelineEvents.length === 0 || timelineEvents[timelineEvents.length - 1].type !== "yawn") {
        timelineEvents.push({ time: timestamp, text: "Yawn Detected", type: "yawn" });
      }
    }
    if (frame.pose?.is_looking_away) {
      if (timelineEvents.length === 0 || timelineEvents[timelineEvents.length - 1].type !== "distracted") {
        timelineEvents.push({ time: timestamp, text: "User Distracted (Looked Away)", type: "distracted" });
      }
    }
  });

  // Limit log count
  const displayEvents = timelineEvents.slice(-6);

  // Format session time
  const formatTime = (seconds) => {
    const mins = Math.floor(seconds / 60);
    const secs = seconds % 60;
    return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
  };

  // Download Report
  const handleDownload = () => {
    const reportData = {
      session_summary: {
        duration_seconds: sessionTime,
        focus_index_percent: Math.round(focusIndex),
        dominant_emotion: topEmotion,
        dominant_emotion_percentage: Math.round(topEmotionPercentage),
        blinks: blinkCount,
        yawns: yawnCount,
        face_detection_accuracy: Math.round(faceDetectionRate),
      },
      emotion_distribution: emotionCounts,
      all_events: timelineEvents,
      history_raw: history.map(f => ({
        timestamp_index: f.fps,
        dominant_emotion: f.dominant_emotion,
        focus_status: f.pose?.is_looking_away ? "distracted" : "focused",
        ear: f.metrics?.ear,
        mor: f.metrics?.mor
      }))
    };

    const dataStr = "data:text/json;charset=utf-8," + encodeURIComponent(JSON.stringify(reportData, null, 2));
    const downloadAnchor = document.createElement('a');
    downloadAnchor.setAttribute("href", dataStr);
    downloadAnchor.setAttribute("download", `AI_Behavior_Report_${new Date().toISOString().slice(0, 10)}.json`);
    document.body.appendChild(downloadAnchor);
    downloadAnchor.click();
    downloadAnchor.remove();
  };

  return (
    <div className="modal-backdrop">
      <div className="modal-content">
        <div className="modal-header">
          <h2 className="modal-title" style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Award style={{ color: 'var(--emotion-color)' }} />
            Session Analytics Report
          </h2>
          <button className="modal-close" onClick={onClose}>
            <X size={20} />
          </button>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem' }}>
            A comprehensive overview of your facial expressions, sentiment analysis, and attentiveness metrics during this session.
          </p>

          {/* 3x3 Stats Grid */}
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '12px' }}>
            <div style={{ background: 'rgba(255,255,255,0.02)', border: '1px solid var(--card-border)', borderRadius: '12px', padding: '16px', textAlign: 'center' }}>
              <Clock size={20} style={{ color: 'var(--text-secondary)', marginBottom: '8px' }} />
              <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', fontWeight: 600 }}>DURATION</div>
              <div style={{ fontSize: '1.2rem', fontWeight: 800, marginTop: '4px' }}>{formatTime(sessionTime)}</div>
            </div>
            
            <div style={{ background: 'rgba(255,255,255,0.02)', border: '1px solid var(--card-border)', borderRadius: '12px', padding: '16px', textAlign: 'center' }}>
              <Heart size={20} style={{ color: 'var(--color-happy)', marginBottom: '8px' }} />
              <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', fontWeight: 600 }}>DOMINANT MOOD</div>
              <div style={{ fontSize: '1.2rem', fontWeight: 800, marginTop: '4px', color: 'var(--emotion-color)' }}>{topEmotion}</div>
              <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>{Math.round(topEmotionPercentage)}% prevalence</div>
            </div>

            <div style={{ background: 'rgba(255,255,255,0.02)', border: '1px solid var(--card-border)', borderRadius: '12px', padding: '16px', textAlign: 'center' }}>
              <Eye size={20} style={{ color: 'var(--success)', marginBottom: '8px' }} />
              <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', fontWeight: 600 }}>ATTENTION RATE</div>
              <div style={{ fontSize: '1.2rem', fontWeight: 800, marginTop: '4px', color: 'var(--success)' }}>{Math.round(focusIndex)}%</div>
            </div>
          </div>

          {/* Detailed metrics table */}
          <div style={{ border: '1px solid var(--card-border)', borderRadius: '12px', overflow: 'hidden' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.85rem' }}>
              <tbody>
                <tr style={{ background: 'rgba(255,255,255,0.02)', borderBottom: '1px solid var(--card-border)' }}>
                  <td style={{ padding: '12px 16px', color: 'var(--text-secondary)' }}>Total Frames Logged</td>
                  <td style={{ padding: '12px 16px', fontWeight: 600, textAlign: 'right' }}>{totalFrames}</td>
                </tr>
                <tr style={{ borderBottom: '1px solid var(--card-border)' }}>
                  <td style={{ padding: '12px 16px', color: 'var(--text-secondary)' }}>Blink Count</td>
                  <td style={{ padding: '12px 16px', fontWeight: 600, textAlign: 'right' }}>{blinkCount}</td>
                </tr>
                <tr style={{ background: 'rgba(255,255,255,0.02)', borderBottom: '1px solid var(--card-border)' }}>
                  <td style={{ padding: '12px 16px', color: 'var(--text-secondary)' }}>Yawn Count</td>
                  <td style={{ padding: '12px 16px', fontWeight: 600, textAlign: 'right' }}>{yawnCount}</td>
                </tr>
                <tr>
                  <td style={{ padding: '12px 16px', color: 'var(--text-secondary)' }}>Camera Tracking Rate</td>
                  <td style={{ padding: '12px 16px', fontWeight: 600, textAlign: 'right' }}>{Math.round(faceDetectionRate)}%</td>
                </tr>
              </tbody>
            </table>
          </div>

          {/* Timeline Events Log */}
          <div>
            <h4 style={{ fontFamily: 'var(--font-heading)', fontSize: '0.95rem', marginBottom: '8px' }}>Log Alerts Timeline</h4>
            <div style={{ 
              background: 'rgba(0,0,0,0.15)', 
              borderRadius: '12px', 
              padding: '12px 16px', 
              border: '1px solid var(--card-border)',
              display: 'flex',
              flexDirection: 'column',
              gap: '8px',
              maxHeight: '160px',
              overflowY: 'auto'
            }}>
              {displayEvents.length > 0 ? displayEvents.map((evt, idx) => (
                <div key={idx} style={{ display: 'flex', gap: '8px', fontSize: '0.8rem', borderBottom: idx < displayEvents.length-1 ? '1px solid rgba(255,255,255,0.02)' : 'none', paddingBottom: '4px' }}>
                  <span style={{ color: 'var(--emotion-color)', fontWeight: 700 }}>[{evt.time}]</span>
                  <span style={{ color: evt.type === 'drowsy' ? 'var(--danger)' : 'var(--warning)' }}>{evt.text}</span>
                </div>
              )) : (
                <div style={{ textAlign: 'center', color: 'var(--text-muted)', fontSize: '0.8rem', padding: '12px' }}>
                  Perfect attention! No drowsiness or distraction warnings triggered.
                </div>
              )}
            </div>
          </div>
        </div>

        <div style={{ display: 'flex', gap: '12px', borderTop: '1px solid var(--card-border)', paddingTop: '20px', marginTop: '8px' }}>
          <button className="btn btn-secondary" onClick={onClose} style={{ flex: 1, justifyContent: 'center' }}>
            Back to Dashboard
          </button>
          <button className="btn btn-primary" onClick={handleDownload} style={{ flex: 1, justifyContent: 'center' }}>
            <Download size={18} />
            Download Log (.json)
          </button>
        </div>
      </div>
    </div>
  );
};

export default SessionReport;
