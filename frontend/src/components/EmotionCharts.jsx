import React from 'react';
import { Line } from 'react-chartjs-2';
import 'chart.js/auto';
import { BarChart2, TrendingUp } from 'lucide-react';

const EMOTIONS_LIST = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral'];

const EMOTION_COLORS = {
  Neutral: '#3b82f6',
  Happy: '#f59e0b',
  Sad: '#06b6d4',
  Angry: '#ef4444',
  Fear: '#8b5cf6',
  Surprise: '#ec4899',
  Disgust: '#10b981',
};

const ZERO_EMOTIONS = {
  Angry: 0,
  Disgust: 0,
  Fear: 0,
  Happy: 0,
  Sad: 0,
  Surprise: 0,
  Neutral: 0,
};

const EmotionCharts = ({ lastResult, history }) => {
  const currentEmotions =
    lastResult?.face_detected && lastResult.emotions ? lastResult.emotions : ZERO_EMOTIONS;

  const lineLabels = history.map((entry, index) => entry.timeLabel || `${index + 1}`);
  const getHistoryDataset = (emotionName, color) => ({
    label: emotionName,
    data: history.map((res) =>
      res?.face_detected && res.emotions ? Math.round((res.emotions[emotionName] || 0) * 1000) / 10 : 0
    ),
    borderColor: color,
    backgroundColor: `${color}15`,
    tension: 0.3,
    borderWidth: 2,
    pointRadius: history.length > 20 ? 0 : 2,
    fill: true,
  });

  const lineChartData = {
    labels: lineLabels.length > 0 ? lineLabels : ['0:00'],
    datasets: [
      getHistoryDataset('Happy', EMOTION_COLORS.Happy),
      getHistoryDataset('Surprise', EMOTION_COLORS.Surprise),
      getHistoryDataset('Sad', EMOTION_COLORS.Sad),
      getHistoryDataset('Angry', EMOTION_COLORS.Angry),
      getHistoryDataset('Neutral', EMOTION_COLORS.Neutral),
    ],
  };

  const lineChartOptions = {
    responsive: true,
    maintainAspectRatio: false,
    animation: { duration: 150 },
    plugins: {
      legend: {
        position: 'top',
        labels: {
          color: '#9ca3af',
          font: { family: "'Plus Jakarta Sans', sans-serif", size: 11, weight: '500' },
          boxWidth: 8,
          usePointStyle: true,
        },
      },
      tooltip: {
        mode: 'index',
        intersect: false,
      },
    },
    scales: {
      x: {
        grid: { display: false },
        ticks: { color: '#6b7280', font: { size: 10 }, maxTicksLimit: 8 },
      },
      y: {
        min: 0,
        max: 100,
        grid: { color: 'rgba(255, 255, 255, 0.03)' },
        ticks: { color: '#6b7280', font: { size: 10 }, callback: (value) => `${value}%` },
      },
    },
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
      {/* 1. Real-Time Emotion Confidence Bars */}
      <div className="dashboard-card">
        <div className="dashboard-card-title">
          <BarChart2 size={20} />
          Emotion Probabilities
        </div>

        <div className="emotion-bars-container">
          {EMOTIONS_LIST.map((emotion) => {
            const val = currentEmotions[emotion] || 0;
            const percent = Math.round(val * 100);
            const color = EMOTION_COLORS[emotion];

            return (
              <div className="emotion-bar-row" key={emotion}>
                <span className="emotion-label">{emotion}</span>
                <div className="emotion-bar-bg">
                  <div
                    className="emotion-bar-fill"
                    style={{
                      width: `${percent}%`,
                      '--fill-color': color,
                    }}
                  />
                </div>
                <span className="emotion-percentage">{percent}%</span>
              </div>
            );
          })}
        </div>
      </div>

      {/* 2. Scrolling Timeline Line Chart */}
      <div className="dashboard-card" style={{ flex: 1, minHeight: '300px' }}>
        <div className="dashboard-card-title">
          <TrendingUp size={20} />
          Session Sentiment History
        </div>

        <div style={{ position: 'relative', width: '100%', height: '240px', marginTop: '10px' }}>
          {history.length > 0 ? (
            <Line data={lineChartData} options={lineChartOptions} />
          ) : (
            <div
              style={{
                display: 'flex',
                height: '100%',
                alignItems: 'center',
                justifyContent: 'center',
                color: 'var(--text-secondary)',
                fontSize: '0.85rem',
              }}
            >
              No history data. Start the session to track sentiment.
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default EmotionCharts;
