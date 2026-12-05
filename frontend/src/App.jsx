import React, { useState, useEffect, useRef, useCallback, lazy, Suspense } from 'react';
import WebcamStream from './components/WebcamStream';
import EmotionCharts from './components/EmotionCharts';
import InfoPanel from './components/InfoPanel';
import './App.css';

const SessionReport = lazy(() => import('./components/SessionReport'));

const DROWSY_HOLD_MS = 1000;
const YAWN_HOLD_MS = 600;

function formatElapsed(seconds) {
  const mins = Math.floor(seconds / 60);
  const secs = seconds % 60;
  return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
}

function resolveCloudEndpoints() {
  const envWs = import.meta.env.VITE_WS_URL;
  if (envWs) {
    let wsUrl = envWs;
    if (wsUrl.startsWith('http://')) wsUrl = wsUrl.replace('http://', 'ws://');
    if (wsUrl.startsWith('https://')) wsUrl = wsUrl.replace('https://', 'wss://');
    const httpUrl = wsUrl.replace(/^wss:/, 'https:').replace(/^ws:/, 'http:').replace(/\/ws$/, '/analyze');
    return { wsUrl, analyzeUrl: httpUrl };
  }

  if (typeof window !== 'undefined') {
    const isLocalDev = window.location.hostname === 'localhost' && window.location.port === '5173';
    if (isLocalDev) {
      return {
        wsUrl: 'ws://127.0.0.1:8000/ws',
        analyzeUrl: 'http://127.0.0.1:8000/analyze',
      };
    }
    const wsProto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    return {
      wsUrl: `${wsProto}//${window.location.host}/api/ws`,
      analyzeUrl: `${window.location.origin}/api/analyze`,
    };
  }

  return { wsUrl: 'ws://127.0.0.1:8000/ws', analyzeUrl: 'http://127.0.0.1:8000/analyze' };
}

function App() {
  const [engineMode, setEngineMode] = useState('edge'); // 'edge' (Browser WASM) | 'cloud' (FastAPI)
  const [wsConnected, setWsConnected] = useState(false);
  const [cloudTransport, setCloudTransport] = useState('ws'); // 'ws' | 'http'
  const [isSessionActive, setIsSessionActive] = useState(false);
  const [classifierMode, setClassifierMode] = useState('landmark');
  const [isCalibrated, setIsCalibrated] = useState(false);

  // Real-Time Analytics State
  const [lastResult, setLastResult] = useState(null);
  const [chartHistory, setChartHistory] = useState([]);
  const [sessionSamples, setSessionSamples] = useState([]);
  const [eventLog, setEventLog] = useState([]);

  // Attention Tracker counters
  const [blinkCount, setBlinkCount] = useState(0);
  const [yawnCount, setYawnCount] = useState(0);
  const [focusIndex, setFocusIndex] = useState(100);
  const [sessionTime, setSessionTime] = useState(0);
  const [frameTotals, setFrameTotals] = useState({ total: 0, detected: 0 });

  const statsRef = useRef({
    totalFrames: 0,
    detectedFrames: 0,
    focusedFrames: 0,
    eyesClosedPrev: false,
    eyesClosedSince: null,
    drowsyLoggedForClosure: false,
    yawningSince: null,
    yawnCountedForHold: false,
    lastChartPushMs: 0,
    lastSamplePushSec: -1,
    sessionStartMs: 0,
  });

  const [isReportOpen, setIsReportOpen] = useState(false);
  const socketRef = useRef(null);
  const timerRef = useRef(null);
  const httpPendingRef = useRef(false);
  const endpointsRef = useRef(resolveCloudEndpoints());

  const appendEvent = useCallback((type, text, elapsedSec) => {
    const timeLabel = formatElapsed(elapsedSec);
    setEventLog((prev) => {
      const last = prev[prev.length - 1];
      if (last && last.type === type && elapsedSec - last.elapsedSec < 3) {
        return prev;
      }
      return [...prev, { time: timeLabel, elapsedSec, type, text }];
    });
  }, []);

  // Unified frame result processor for both Edge AI and Cloud FastAPI
  const processAnalysisResult = useCallback(
    (rawData) => {
      if (!rawData || rawData.error) return;

      const now = performance.now();
      const elapsedSec = Math.max(
        0,
        Math.floor((now - statsRef.current.sessionStartMs) / 1000)
      );
      const timeLabel = formatElapsed(elapsedSec);

      statsRef.current.totalFrames += 1;
      let enriched = rawData;

      if (rawData.face_detected) {
        statsRef.current.detectedFrames += 1;

        const eyesClosedCurr = Boolean(rawData.metrics?.eyes_closed);
        const jawYawningCurr = Boolean(rawData.metrics?.yawning);
        const lookingAwayCurr = Boolean(rawData.pose?.is_looking_away);

        // 1. Blink vs Sustained Drowsiness
        if (!statsRef.current.eyesClosedPrev && eyesClosedCurr) {
          setBlinkCount((c) => c + 1);
          statsRef.current.eyesClosedSince = now;
          statsRef.current.drowsyLoggedForClosure = false;
        } else if (!eyesClosedCurr) {
          statsRef.current.eyesClosedSince = null;
          statsRef.current.drowsyLoggedForClosure = false;
        }

        const closedDuration = statsRef.current.eyesClosedSince
          ? now - statsRef.current.eyesClosedSince
          : 0;
        const isDrowsy = eyesClosedCurr && closedDuration >= DROWSY_HOLD_MS;
        if (isDrowsy && !statsRef.current.drowsyLoggedForClosure) {
          statsRef.current.drowsyLoggedForClosure = true;
          appendEvent('drowsy', 'Drowsiness Alert: Sustained Eye Closure', elapsedSec);
        }

        // 2. Sustained Yawn Detection
        if (jawYawningCurr) {
          if (!statsRef.current.yawningSince) {
            statsRef.current.yawningSince = now;
            statsRef.current.yawnCountedForHold = false;
          } else if (
            !statsRef.current.yawnCountedForHold &&
            now - statsRef.current.yawningSince >= YAWN_HOLD_MS
          ) {
            statsRef.current.yawnCountedForHold = true;
            setYawnCount((c) => c + 1);
            appendEvent('yawn', 'Yawn Detected', elapsedSec);
          }
        } else {
          statsRef.current.yawningSince = null;
          statsRef.current.yawnCountedForHold = false;
        }

        if (lookingAwayCurr) {
          appendEvent('distracted', 'User Distracted (Looked Away)', elapsedSec);
        }

        statsRef.current.eyesClosedPrev = eyesClosedCurr;

        // 3. Focus score
        const isFocused = !lookingAwayCurr && !isDrowsy;
        if (isFocused) {
          statsRef.current.focusedFrames += 1;
        }
        const score =
          statsRef.current.detectedFrames > 0
            ? (statsRef.current.focusedFrames / statsRef.current.detectedFrames) * 100
            : 100;
        setFocusIndex(score);

        enriched = {
          ...rawData,
          metrics: {
            ...rawData.metrics,
            drowsy: isDrowsy,
          },
        };

        // Throttle chart updates (~2Hz) so Chart.js stays smooth
        if (now - statsRef.current.lastChartPushMs >= 500) {
          statsRef.current.lastChartPushMs = now;
          setChartHistory((prev) => {
            const next = [...prev, { ...enriched, timeLabel, elapsedSeconds: elapsedSec }];
            if (next.length > 40) next.shift();
            return next;
          });
        }
      } else {
        statsRef.current.eyesClosedPrev = false;
        statsRef.current.eyesClosedSince = null;
        statsRef.current.yawningSince = null;
      }

      // 1-second session sample for accurate full-session report
      if (elapsedSec > statsRef.current.lastSamplePushSec) {
        statsRef.current.lastSamplePushSec = elapsedSec;
        setSessionSamples((prev) => [
          ...prev,
          { ...enriched, timeLabel, elapsedSeconds: elapsedSec },
        ]);
      }

      setFrameTotals({
        total: statsRef.current.totalFrames,
        detected: statsRef.current.detectedFrames,
      });
      setLastResult(enriched);
    },
    [appendEvent]
  );

  const disconnectCloud = useCallback(() => {
    if (socketRef.current) {
      socketRef.current.close();
      socketRef.current = null;
    }
    setWsConnected(false);
  }, []);

  const connectWS = useCallback(() => {
    if (socketRef.current) return;

    const { wsUrl } = endpointsRef.current;
    const ws = new WebSocket(wsUrl);
    setCloudTransport('ws');

    ws.onopen = () => {
      setWsConnected(true);
    };

    ws.onclose = () => {
      socketRef.current = null;
      // Fall back to HTTP POST /api/analyze if WS drops or isn't supported
      setCloudTransport('http');
      setWsConnected(true);
    };

    ws.onerror = () => {
      setCloudTransport('http');
      setWsConnected(true);
    };

    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        processAnalysisResult(data);
      } catch (err) {
        console.error('Failed to parse WebSocket response:', err);
      }
    };

    socketRef.current = ws;
  }, [processAnalysisResult]);

  // Manage cloud socket when engineMode toggles during an active session
  useEffect(() => {
    if (!isSessionActive) return;
    if (engineMode === 'cloud') {
      connectWS();
    } else {
      disconnectCloud();
    }
  }, [engineMode, isSessionActive, connectWS, disconnectCloud]);

  const sendFrame = useCallback(
    (base64Frame) => {
      if (
        cloudTransport === 'ws' &&
        socketRef.current &&
        socketRef.current.readyState === WebSocket.OPEN
      ) {
        socketRef.current.send(
          JSON.stringify({
            frame: base64Frame,
            mode: classifierMode,
          })
        );
        return;
      }

      if (cloudTransport === 'http' && !httpPendingRef.current) {
        httpPendingRef.current = true;
        fetch(endpointsRef.current.analyzeUrl, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ frame: base64Frame, mode: classifierMode }),
        })
          .then((res) => (res.ok ? res.json() : null))
          .then((data) => {
            if (data) processAnalysisResult(data);
          })
          .catch((err) => console.error('Cloud HTTP analyze error:', err))
          .finally(() => {
            httpPendingRef.current = false;
          });
      }
    },
    [classifierMode, cloudTransport, processAnalysisResult]
  );

  const startSession = () => {
    statsRef.current = {
      totalFrames: 0,
      detectedFrames: 0,
      focusedFrames: 0,
      eyesClosedPrev: false,
      eyesClosedSince: null,
      drowsyLoggedForClosure: false,
      yawningSince: null,
      yawnCountedForHold: false,
      lastChartPushMs: 0,
      lastSamplePushSec: -1,
      sessionStartMs: performance.now(),
    };
    setBlinkCount(0);
    setYawnCount(0);
    setFocusIndex(100);
    setSessionTime(0);
    setChartHistory([]);
    setSessionSamples([]);
    setEventLog([]);
    setFrameTotals({ total: 0, detected: 0 });
    setLastResult(null);

    if (engineMode === 'cloud') {
      connectWS();
    }
    setIsSessionActive(true);

    clearInterval(timerRef.current);
    timerRef.current = setInterval(() => {
      setSessionTime((t) => t + 1);
    }, 1000);
  };

  const stopSession = () => {
    clearInterval(timerRef.current);
    setIsSessionActive(false);
    disconnectCloud();
    setIsReportOpen(true);
  };

  useEffect(() => {
    return () => {
      disconnectCloud();
      clearInterval(timerRef.current);
    };
  }, [disconnectCloud]);

  const getThemeClass = () => {
    if (!isSessionActive || !lastResult?.face_detected) return 'theme-neutral';
    const dom = lastResult.dominant_emotion?.toLowerCase() || 'neutral';
    return `theme-${dom}`;
  };

  const pipelineOnline = engineMode === 'edge' ? isSessionActive : wsConnected;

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
          {isSessionActive && (
            <div className="status-indicator" style={{ fontFamily: 'monospace' }}>
              {formatElapsed(sessionTime)}
            </div>
          )}
          <div className="status-indicator">
            <span className={`status-dot ${pipelineOnline ? 'online' : ''}`}></span>
            {isSessionActive
              ? engineMode === 'edge'
                ? 'EDGE AI ACTIVE'
                : wsConnected
                ? `CLOUD ${cloudTransport.toUpperCase()} STREAM`
                : 'CONNECTING TO PIPELINE...'
              : 'PIPELINE STANDBY'}
          </div>
        </div>
      </header>

      {/* Main Grid Content */}
      <main className="dashboard-grid">
        <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
          <WebcamStream
            engineMode={engineMode}
            setEngineMode={setEngineMode}
            wsConnected={wsConnected}
            sendFrame={sendFrame}
            onEdgeResult={processAnalysisResult}
            lastResult={lastResult}
            isSessionActive={isSessionActive}
            startSession={startSession}
            stopSession={stopSession}
            classifierMode={classifierMode}
            setClassifierMode={setClassifierMode}
            isCalibrated={isCalibrated}
            onCalibrateChange={setIsCalibrated}
          />
          <InfoPanel
            lastResult={lastResult}
            blinkCount={blinkCount}
            yawnCount={yawnCount}
            focusIndex={focusIndex}
            sessionTime={sessionTime}
            engineMode={engineMode}
            classifierMode={classifierMode}
            eventLog={eventLog}
            isCalibrated={isCalibrated}
          />
        </div>

        <EmotionCharts lastResult={lastResult} history={chartHistory} />
      </main>

      {isReportOpen && (
        <Suspense fallback={null}>
          <SessionReport
            isOpen={isReportOpen}
            onClose={() => setIsReportOpen(false)}
            sessionSamples={sessionSamples}
            eventLog={eventLog}
            blinkCount={blinkCount}
            yawnCount={yawnCount}
            sessionTime={sessionTime}
            focusIndex={focusIndex}
            totalFramesProcessed={frameTotals.total}
            detectedFramesCount={frameTotals.detected}
            engineMode={engineMode}
          />
        </Suspense>
      )}
    </div>
  );
}

export default App;
