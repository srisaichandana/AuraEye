const MODEL_ASSET_URL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

const OUTLINE_INDICES = [
  10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
  400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21,
  54, 103, 67, 109,
];
const LIPS_INDICES = [
  78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82,
  81, 80, 191,
];
const LEFT_EYE_INDICES = [
  362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398,
];
const RIGHT_EYE_INDICES = [
  33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
];
const LEFT_EYEBROW_INDICES = [276, 283, 282, 295, 285, 300, 293, 334, 296, 336];
const RIGHT_EYEBROW_INDICES = [46, 53, 52, 65, 55, 70, 63, 105, 66, 107];
const NOSE_INDICES = [1, 2, 98, 327, 278, 48, 220, 440, 4, 5, 6, 197, 195, 168, 8];

let landmarkerPromise = null;

/**
 * Lazily load and cache the MediaPipe FaceLandmarker WASM/WebGL instance.
 */
export async function getEdgeLandmarker() {
  if (!landmarkerPromise) {
    landmarkerPromise = (async () => {
      const { FaceLandmarker, FilesetResolver } = await import('@mediapipe/tasks-vision');
      const vision = await FilesetResolver.forVisionTasks('/mediapipe/wasm');
      try {
        return await FaceLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: MODEL_ASSET_URL,
            delegate: 'GPU',
          },
          runningMode: 'VIDEO',
          outputFaceBlendshapes: true,
          outputFacialTransformationMatrixes: true,
          numFaces: 1,
        });
      } catch {
        // Fallback to CPU delegate if WebGL GPU delegate is unavailable
        return await FaceLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: MODEL_ASSET_URL,
            delegate: 'CPU',
          },
          runningMode: 'VIDEO',
          outputFaceBlendshapes: true,
          outputFacialTransformationMatrixes: true,
          numFaces: 1,
        });
      }
    })().catch((err) => {
      landmarkerPromise = null;
      throw err;
    });
  }
  return landmarkerPromise;
}

function classifyBlendshapes(blendshapesMap) {
  const get = (name) => blendshapesMap[name] ?? 0;

  const smile = (get('mouthSmileLeft') + get('mouthSmileRight')) / 2;
  const browDown = (get('browDownLeft') + get('browDownRight')) / 2;
  const frown = (get('mouthFrownLeft') + get('mouthFrownRight')) / 2;
  const browUp = (get('browOuterUpLeft') + get('browOuterUpRight')) / 2;
  const jawOpen = get('jawOpen');
  const eyeWide = (get('eyeWideLeft') + get('eyeWideRight')) / 2;
  const surprise = (browUp + jawOpen + eyeWide * 0.5) / 2.2;
  const sneer = (get('noseSneerLeft') + get('noseSneerRight')) / 2;
  const lipUp = (get('mouthUpperUpLeft') + get('mouthUpperUpRight')) / 2;
  const disgust = Math.max(sneer * 2.2, lipUp * 1.8);
  const innerBrowUp = get('browInnerUp') || (get('browInnerUpLeft') + get('browInnerUpRight')) / 2;
  const fear = (innerBrowUp + get('mouthPucker') + eyeWide * 0.7) / 2.2;

  const raw = {
    Happy: smile * 1.65,
    Angry: browDown * 1.55,
    Sad: frown * 1.25 + innerBrowUp * 0.25,
    Surprise: surprise * 1.35,
    Disgust: disgust,
    Fear: fear * 1.25,
  };

  const activeScore = Object.values(raw).reduce((acc, v) => acc + v, 0);
  raw.Neutral = Math.max(0.12, 1.0 - activeScore);

  const clamped = {};
  let total = 0;
  for (const [k, v] of Object.entries(raw)) {
    const c = Math.max(0, Math.min(1, v));
    clamped[k] = c;
    total += c;
  }

  const probs = {};
  let dominant = 'Neutral';
  let bestVal = -1;
  for (const [k, v] of Object.entries(clamped)) {
    const norm = total > 0 ? v / total : k === 'Neutral' ? 1 : 0;
    probs[k] = norm;
    if (norm > bestVal) {
      bestVal = norm;
      dominant = k;
    }
  }

  return { emotions: probs, dominant_emotion: dominant };
}

function pickLandmarks(faceLandmarks, indices) {
  return indices.map((idx) => ({
    x: faceLandmarks[idx]?.x ?? 0,
    y: faceLandmarks[idx]?.y ?? 0,
  }));
}

/**
 * Stateful per-session browser analyzer with EMA head-pose smoothing and calibration.
 */
export class EdgeSessionAnalyzer {
  constructor() {
    this.pitchEma = null;
    this.yawEma = null;
    this.rollEma = null;
    this.alpha = 0.25;
    this.calibration = { pitch: 0, yaw: 0, roll: 0 };
    this.lastRawPose = { pitch: 0, yaw: 0, roll: 0 };
    this.frameCount = 0;
    this.startTime = performance.now();
  }

  reset() {
    this.pitchEma = null;
    this.yawEma = null;
    this.rollEma = null;
    this.frameCount = 0;
    this.startTime = performance.now();
  }

  calibrateNeutral() {
    this.calibration = { ...this.lastRawPose };
  }

  clearCalibration() {
    this.calibration = { pitch: 0, yaw: 0, roll: 0 };
  }

  analyzeVideoFrame(landmarker, videoEl, timestampMs) {
    const t0 = performance.now();
    const results = landmarker.detectForVideo(videoEl, timestampMs);
    const latency = (performance.now() - t0) / 1000;

    this.frameCount += 1;
    const elapsedSec = (performance.now() - this.startTime) / 1000;
    const fps = elapsedSec > 0 ? this.frameCount / elapsedSec : 0;

    if (!results.faceLandmarks || results.faceLandmarks.length === 0) {
      return { face_detected: false, latency, fps };
    }

    const faceLandmarks = results.faceLandmarks[0];
    const blendshapesMap = {};
    if (results.faceBlendshapes?.[0]?.categories) {
      for (const cat of results.faceBlendshapes[0].categories) {
        blendshapesMap[cat.categoryName] = cat.score;
      }
    }

    let xmin = 1;
    let ymin = 1;
    let xmax = 0;
    let ymax = 0;
    for (const lm of faceLandmarks) {
      if (lm.x < xmin) xmin = lm.x;
      if (lm.y < ymin) ymin = lm.y;
      if (lm.x > xmax) xmax = lm.x;
      if (lm.y > ymax) ymax = lm.y;
    }

    const eyeBlinkLeft = blendshapesMap.eyeBlinkLeft ?? 0;
    const eyeBlinkRight = blendshapesMap.eyeBlinkRight ?? 0;
    const jawOpen = blendshapesMap.jawOpen ?? 0;
    const ear = 0.35 - Math.max(eyeBlinkLeft, eyeBlinkRight) * 0.3;
    const mor = jawOpen;
    const eyesClosed = eyeBlinkLeft > 0.55 || eyeBlinkRight > 0.55;
    const yawning = jawOpen > 0.55;

    // Extract 3D orientation from transformation matrix (4x4 column-major)
    let rawPitch = 0;
    let rawYaw = 0;
    let rawRoll = 0;
    let lookVecX = 0;
    let lookVecY = 0;

    const matrix = results.facialTransformationMatrixes?.[0]?.data;
    if (matrix && matrix.length >= 16) {
      const r00 = matrix[0];
      const r10 = matrix[1];
      const r01 = matrix[4];
      const r02 = matrix[8];
      const r12 = matrix[9];
      const r22 = matrix[10];

      const radToDeg = 180 / Math.PI;
      rawYaw = Math.atan2(r02, r22) * radToDeg;
      rawPitch = Math.atan2(-r12, Math.sqrt(r02 * r02 + r22 * r22)) * radToDeg;
      rawRoll = Math.atan2(r10, Math.hypot(r00, r01)) * radToDeg;
      lookVecX = r02;
      lookVecY = -r12;
    }

    this.lastRawPose = { pitch: rawPitch, yaw: rawYaw, roll: rawRoll };

    const adjPitch = rawPitch - this.calibration.pitch;
    const adjYaw = rawYaw - this.calibration.yaw;
    const adjRoll = rawRoll - this.calibration.roll;

    if (this.pitchEma === null) {
      this.pitchEma = adjPitch;
      this.yawEma = adjYaw;
      this.rollEma = adjRoll;
    } else {
      const a = this.alpha;
      this.pitchEma = this.pitchEma * (1 - a) + adjPitch * a;
      this.yawEma = this.yawEma * (1 - a) + adjYaw * a;
      this.rollEma = this.rollEma * (1 - a) + adjRoll * a;
    }

    const pitch = this.pitchEma;
    const yaw = this.yawEma;
    const roll = this.rollEma;

    const isLookingAway = Math.abs(yaw) > 20.0 || pitch < -16.0 || pitch > 28.0;
    const nose = faceLandmarks[1] ?? { x: 0.5, y: 0.5 };
    const { emotions, dominant_emotion } = classifyBlendshapes(blendshapesMap);

    return {
      face_detected: true,
      bbox: {
        xmin: Math.max(0, xmin),
        ymin: Math.max(0, ymin),
        xmax: Math.min(1, xmax),
        ymax: Math.min(1, ymax),
      },
      landmarks: {
        outline: pickLandmarks(faceLandmarks, OUTLINE_INDICES),
        lips: pickLandmarks(faceLandmarks, LIPS_INDICES),
        left_eye: pickLandmarks(faceLandmarks, LEFT_EYE_INDICES),
        right_eye: pickLandmarks(faceLandmarks, RIGHT_EYE_INDICES),
        left_eyebrow: pickLandmarks(faceLandmarks, LEFT_EYEBROW_INDICES),
        right_eyebrow: pickLandmarks(faceLandmarks, RIGHT_EYEBROW_INDICES),
        nose: pickLandmarks(faceLandmarks, NOSE_INDICES),
      },
      metrics: {
        ear,
        mor,
        eyes_closed: eyesClosed,
        yawning,
      },
      pose: {
        pitch,
        yaw,
        roll,
        is_looking_away: isLookingAway,
        axis: {
          start: { x: nose.x, y: nose.y },
          end: {
            x: Math.max(0, Math.min(1, nose.x + lookVecX * 0.18)),
            y: Math.max(0, Math.min(1, nose.y + lookVecY * 0.18)),
          },
        },
      },
      emotions,
      dominant_emotion,
      latency,
      fps,
    };
  }
}
