import React, { useState, useEffect, useRef, useCallback } from 'react';
import WebcamStream from './components/WebcamStream';
import EmotionCharts from './components/EmotionCharts';
import InfoPanel from './components/InfoPanel';
import SessionReport from './components/SessionReport';
import { Activity, Shield } from 'lucide-react';
import './App.css';

function App() {
  const [wsConnected, setWsConnected] = useState(false);
  const [isSessionActive, setIsSessionActive] = useState(false);
  const [classifierMode, setClassifierMode] = useState('landmark');
  
  // Real-Time Analytics State
  const [lastResult, setLastResult] = useState(null);
  const [history, setHistory] = useState([]);
  
  // Attention Tracker counters
  const [blinkCount, setBlinkCount] = useState(0);
  const [yawnCount, setYawnCount] = useState(0);
  const [focusIndex, setFocusIndex] = useState(100);
  const [sessionTime, setSessionTime] = useState(0);
  
  // Session tracking helper refs (avoiding stale state closure inside callback)
  const statsRef = useRef({
    totalFrames: 0,
    focusedFrames: 0,
    eyesClosedPrev: false,
    yawningPrev: false,
  });

  const [isReportOpen, setIsReportOpen] = useState(false);
  const socketRef = useRef(null);
  const timerRef = useRef(null);

  // Connect WebSocket
  const connectWS = useCallback(() => {
    if (socketRef.current) return;

    console.log("Connecting to WebSocket...");
    
    // Check for VITE_WS_URL environment variable for production builds
    let wsUrl = import.meta.env.VITE_WS_URL || "ws://localhost:8000/ws";
    // Convert HTTP URLs to WebSockets protocol if needed (Render returns https://)
    if (wsUrl.startsWith("http://")) wsUrl = wsUrl.replace("http://", "ws://");
    if (wsUrl.startsWith("https://")) wsUrl = wsUrl.replace("https://", "wss://");
    
    const ws = new WebSocket(wsUrl);
    
    ws.onopen = () => {
      console.log("Connected to backend.");
      setWsConnected(true);
    };

    ws.onclose = () => {
      console.log("Disconnected from backend.");
      setWsConnected(false);
      socketRef.current = null;
    };

    ws.onerror = (err) => {
      console.error("WebSocket error:", err);
    };

    ws.onmessage = (event) => {
      const data = JSON.parse(event.data);
      if (data.error) {
        console.error("Backend error:", data.error);
        return;
      }

      setLastResult(data);

      if (data.face_detected) {
        // Increment frame count
        statsRef.current.totalFrames += 1;

        // Blinking and Yawning state transitions
        const eyesClosedCurr = data.metrics?.eyes_closed;
        const yawningCurr = data.metrics?.yawning;
        const lookingAwayCurr = data.pose?.is_looking_away;

        // Transition check: Open -> Closed
        if (!statsRef.current.eyesClosedPrev && eyesClosedCurr) {
          setBlinkCount(c => c + 1);
        }
        // Transition check: Closed -> Open Mouth (Yawning)
        if (!statsRef.current.yawningPrev && yawningCurr) {
          setYawnCount(c => c + 1);
        }

        statsRef.current.eyesClosedPrev = eyesClosedCurr;
        statsRef.current.yawningPrev = yawningCurr;

        // Attention Score calculations: Active focus means looking center and eyes open
        const isFocused = !lookingAwayCurr && !eyesClosedCurr;
        if (isFocused) {
          statsRef.current.focusedFrames += 1;
        }

        const score = statsRef.current.totalFrames > 0 
          ? (statsRef.current.focusedFrames / statsRef.current.totalFrames) * 100 
          : 100;
        setFocusIndex(score);

        // Keep rolling history of last 40 frames for the line chart
        setHistory(prev => {
          const next = [...prev, data];
          if (next.length > 40) {
            next.shift();
          }
          return next;
        });
      }
    };

    socketRef.current = ws;
  }, []);

  // Frame sender function
  const sendFrame = useCallback((base64Frame) => {
    if (socketRef.current && socketRef.current.readyState === WebSocket.OPEN) {
      socketRef.current.send(JSON.stringify({
        frame: base64Frame,
        mode: classifierMode
      }));
    }
  }, [classifierMode]);

  // Session start
  const startSession = () => {
    // Reset stats
    statsRef.current = {
      totalFrames: 0,
      focusedFrames: 0,
      eyesClosedPrev: false,
      yawningPrev: false,
    };
    setBlinkCount(0);
    setYawnCount(0);
    setFocusIndex(100);
    setSessionTime(0);
    setHistory([]);
    setLastResult(null);
    
    // Connect socket and activate session
    connectWS();
    setIsSessionActive(true);

    // Timer increment
    timerRef.current = setInterval(() => {
      setSessionTime(t => t + 1);
    }, 1000);
  };

  // Session stop
  const stopSession = () => {
    clearInterval(timerRef.current);
    setIsSessionActive(false);
    
    // Disconnect websocket
    if (socketRef.current) {
      socketRef.current.close();
      socketRef.current = null;
    }
    setWsConnected(false);

    // Show report modal
    setIsReportOpen(true);
  };

  // Close Web Socket connection on unmount
  useEffect(() => {
    return () => {
      if (socketRef.current) socketRef.current.close();
      clearInterval(timerRef.current);
    };
  }, []);

  // Determine active theme modifier based on current emotion
  const getThemeClass = () => {
    if (!isSessionActive || !lastResult?.face_detected) return "theme-neutral";
    const dom = lastResult.dominant_emotion?.toLowerCase() || "neutral";
    return `theme-${dom}`;
  };

  return (
    <div className={`app-container ${getThemeClass()}`}>
      
      {/* Header Panel */}
      <header className="app-header">
        <div className="logo-section">
          <h1>
            AuraEye
            <span className="logo-badge">Focus Suite</span>
          </h1>
        </div>
        <div className="header-status">
          <div className="status-indicator">
            <span className={`status-dot ${wsConnected ? 'online' : ''}`}></span>
            {isSessionActive 
              ? (wsConnected ? "STREAMING TO BACKEND" : "CONNECTING TO PIPELINE...") 
              : "PIPELINE STANDBY"
            }
          </div>
        </div>
      </header>

      {/* Main Grid Content */}
      <main className="dashboard-grid">
        
        {/* Left Side: Live Feed & Analytics */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
          <WebcamStream 
            wsConnected={wsConnected}
            sendFrame={sendFrame}
            lastResult={lastResult}
            isSessionActive={isSessionActive}
            startSession={startSession}
            stopSession={stopSession}
            classifierMode={classifierMode}
            setClassifierMode={setClassifierMode}
          />
          <InfoPanel 
            lastResult={lastResult}
            blinkCount={blinkCount}
            yawnCount={yawnCount}
            focusIndex={focusIndex}
          />
        </div>

        {/* Right Side: Charts */}
        <EmotionCharts 
          lastResult={lastResult}
          history={history}
        />

      </main>

      {/* Analytics Modal Report */}
      <SessionReport 
        isOpen={isReportOpen}
        onClose={() => setIsReportOpen(false)}
        history={history}
        blinkCount={blinkCount}
        yawnCount={yawnCount}
        sessionTime={sessionTime}
        focusIndex={focusIndex}
      />

    </div>
  );
}

export default App;
