import React from 'react';
import { Line } from 'react-chartjs-2';
import 'chart.js/auto'; // Automatically registers all components (CategoryScale, LinearScale, etc.)
import { BarChart2, TrendingUp } from 'lucide-react';

const EmotionCharts = ({ lastResult, history }) => {
  // Default values when no detection is active
  const emotionsList = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"];
  const currentEmotions = (lastResult?.face_detected && lastResult.emotions) ? lastResult.emotions : {
    "Angry": 0, "Disgust": 0, "Fear": 0, "Happy": 0, "Sad": 0, "Surprise": 0, "Neutral": 0
  };

  // Color mappings matching CSS variables
  const emotionColors = {
    "Neutral": "#3b82f6",
    "Happy": "#f59e0b",
    "Sad": "#06b6d4",
    "Angry": "#ef4444",
    "Fear": "#8b5cf6",
    "Surprise": "#ec4899",
    "Disgust": "#10b981"
  };

  // Prepare line chart history data
  // Show the history of confidence for the top emotions: Happy, Sad, Angry, Surprise, Neutral
  const lineLabels = history.map((_, index) => `${index + 1}s`);
  const getHistoryDataset = (emotionName, color) => {
    return {
      label: emotionName,
      data: history.map(res => (res?.face_detected && res.emotions) ? (res.emotions[emotionName] || 0) * 100 : 0),
      borderColor: color,
      backgroundColor: `${color}15`,
      tension: 0.3,
      borderWidth: 2,
      pointRadius: history.length > 20 ? 0 : 2,
      fill: true
    };
  };

  const lineChartData = {
    labels: lineLabels.length > 0 ? lineLabels : ["0s"],
    datasets: [
      getHistoryDataset("Happy", emotionColors["Happy"]),
      getHistoryDataset("Sad", emotionColors["Sad"]),
      getHistoryDataset("Angry", emotionColors["Angry"]),
      getHistoryDataset("Neutral", emotionColors["Neutral"]),
    ]
  };

  const lineChartOptions = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      legend: {
        position: 'top',
        labels: {
          color: '#9ca3af',
          font: { family: "'Plus Jakarta Sans', sans-serif", size: 11, weight: '500' },
          boxWidth: 8,
          usePointStyle: true
        }
      },
      tooltip: {
        mode: 'index',
        intersect: false
      }
    },
    scales: {
      x: {
        grid: { display: false },
        ticks: { color: '#6b7280', font: { size: 10 } }
      },
      y: {
        min: 0,
        max: 100,
        grid: { color: 'rgba(255, 255, 255, 0.03)' },
        ticks: { color: '#6b7280', font: { size: 10 }, callback: value => `${value}%` }
      }
    }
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
          {emotionsList.map(emotion => {
            const val = currentEmotions[emotion] || 0;
            const percent = Math.round(val * 100);
            const color = emotionColors[emotion];
            
            return (
              <div className="emotion-bar-row" key={emotion}>
                <span className="emotion-label">{emotion}</span>
                <div className="emotion-bar-bg">
                  <div 
                    className="emotion-bar-fill"
                    style={{ 
                      width: `${percent}%`, 
                      '--fill-color': color 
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
            <div style={{
              display: 'flex',
              height: '100%',
              alignItems: 'center',
              justifyContent: 'center',
              color: 'var(--text-secondary)',
              fontSize: '0.85rem'
            }}>
              No history data. Start the session to track sentiment.
            </div>
          )}
        </div>
      </div>

    </div>
  );
};

export default EmotionCharts;
