const MODEL_URL = './model/model.json';
const INPUT_SIZE = 416;
// const INPUT_SIZE = 640;
const IOU_THRESHOLD = 0.5;
const MAX_PER_CLASS = 100;
const MAX_TOTAL = 100;
const PRE_NMS_TOPK = 1000;

const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

const CUSTOM_LABELS = ['Woman', 'Man', 'Girl'];
const COCO_LABELS = [
  'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
  'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
  'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
  'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle',
  'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
  'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed',
  'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven',
  'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
];

const statusEl = document.getElementById('status');
const fileInput = document.getElementById('fileInput');
const runBtn = document.getElementById('runBtn');
const warmupBtn = document.getElementById('warmupBtn');
const backendSelect = document.getElementById('backendSelect');
const thSlider = document.getElementById('thSlider');
const thVal = document.getElementById('thVal');
const timingEl = document.getElementById('timing');
const warmupEl = document.getElementById('warmup');
const canvas = document.getElementById('canvas');
const imgEl = document.getElementById('img');

let model = null;
let meanTensor = null;
let stdTensor = null;
let imageLoaded = false;
let activeLabels = CUSTOM_LABELS;

function inferClassCountFromSignature(graphModel) {
  const dim = graphModel?.modelSignature?.outputs?.output_1?.tensorShape?.dim?.[1]?.size;
  const count = Number(dim);
  return Number.isFinite(count) && count > 0 ? count : null;
}

function labelsForClassCount(classCount) {
  if (classCount === CUSTOM_LABELS.length) {
    return { labels: CUSTOM_LABELS, source: 'custom' };
  }
  if (classCount === COCO_LABELS.length) {
    return { labels: COCO_LABELS, source: 'coco' };
  }

  const fallback = Array.from({ length: classCount }, (_, i) => `class_${i}`);
  return { labels: fallback, source: 'generated' };
}

function setStatus(msg) {
  statusEl.textContent = msg;
}

function setTiming(msg) {
  timingEl.textContent = msg;
}

function setWarmup(msg) {
  warmupEl.textContent = msg;
}

function clamp(v, min, max) {
  return Math.max(min, Math.min(max, v));
}

function iou(boxA, boxB) {
  const x1 = Math.max(boxA[0], boxB[0]);
  const y1 = Math.max(boxA[1], boxB[1]);
  const x2 = Math.min(boxA[2], boxB[2]);
  const y2 = Math.min(boxA[3], boxB[3]);

  const interW = Math.max(0, x2 - x1);
  const interH = Math.max(0, y2 - y1);
  const inter = interW * interH;
  if (inter <= 0) return 0;

  const areaA = Math.max(0, boxA[2] - boxA[0]) * Math.max(0, boxA[3] - boxA[1]);
  const areaB = Math.max(0, boxB[2] - boxB[0]) * Math.max(0, boxB[3] - boxB[1]);
  return inter / (areaA + areaB - inter + 1e-6);
}

function nms(boxes, scores, iouThreshold, maxDetections) {
  const order = scores.map((s, i) => i).sort((a, b) => scores[b] - scores[a]);
  const keep = [];

  while (order.length && keep.length < maxDetections) {
    const i = order.shift();
    let shouldKeep = true;
    for (const j of keep) {
      if (iou(boxes[i], boxes[j]) > iouThreshold) {
        shouldKeep = false;
        break;
      }
    }
    if (shouldKeep) keep.push(i);
  }

  return keep;
}

function drawDetections(detections, width, height) {
  const ctx = canvas.getContext('2d');
  canvas.width = width;
  canvas.height = height;
  ctx.drawImage(imgEl, 0, 0, width, height);

  ctx.lineWidth = 2;
  ctx.font = '16px sans-serif';

  for (const det of detections) {
    const [x1, y1, x2, y2] = det.box;
    const color = `hsl(${(det.classId * 37) % 360}, 90%, 45%)`;
    ctx.strokeStyle = color;
    ctx.fillStyle = color;

    const w = x2 - x1;
    const h = y2 - y1;
    ctx.strokeRect(x1, y1, w, h);

    const name = activeLabels[det.classId] ?? `class_${det.classId}`;
    const label = `${name} ${(det.score * 100).toFixed(1)}%`;
    const textY = y1 - 6 < 12 ? y1 + 14 : y1 - 6;
    ctx.fillText(label, x1 + 2, textY);
  }
}

async function runDetection() {
  if (!model || !imageLoaded) return;

  runBtn.disabled = true;
  setStatus('Running inference...');
  setTiming('Inference: running...');

  const origW = imgEl.naturalWidth;
  const origH = imgEl.naturalHeight;

  const inputTensor = tf.tidy(() => {
    const img = tf.browser.fromPixels(imgEl);
    const resized = tf.image.resizeBilinear(img, [INPUT_SIZE, INPUT_SIZE]);
    const normalized = resized.toFloat().div(255).sub(meanTensor).div(stdTensor);
    return normalized.expandDims(0);
  });

  const scaleFactor = tf.tensor2d([[INPUT_SIZE / origH, INPUT_SIZE / origW]]);

  let outputs;
  const t0 = performance.now();
  try {
    outputs = await model.executeAsync(
      { image: inputTensor, scale_factor: scaleFactor },
      ['output_0', 'output_1']
    );
  } catch (err) {
    console.error(err);
    setStatus('Inference failed. Check console for details.');
    setTiming('Inference: failed');
    inputTensor.dispose();
    scaleFactor.dispose();
    runBtn.disabled = false;
    return;
  }
  const t1 = performance.now();

  const boxesTensor = outputs[0];
  const scoresTensor = outputs[1];

  const boxesArr = await boxesTensor.array();
  const scoresArr = await scoresTensor.array();

  inputTensor.dispose();
  scaleFactor.dispose();
  boxesTensor.dispose();
  scoresTensor.dispose();

  const boxes = boxesArr[0];
  const scores = scoresArr[0];
  const classCount = scores.length;

  if (activeLabels.length !== classCount) {
    const resolved = labelsForClassCount(classCount);
    activeLabels = resolved.labels;
    console.info(`Detected ${classCount} classes. Using ${resolved.source} labels.`);
  }

  const threshold = parseFloat(thSlider.value);
  const detections = [];

  for (let c = 0; c < scores.length; c++) {
    const classScores = scores[c];
    const candidates = [];

    for (let i = 0; i < classScores.length; i++) {
      const score = classScores[i];
      if (score >= threshold) {
        candidates.push({ idx: i, score });
      }
    }

    if (!candidates.length) continue;

    candidates.sort((a, b) => b.score - a.score);
    const pre = candidates.slice(0, PRE_NMS_TOPK);

    const preBoxes = pre.map(cand => boxes[cand.idx]);
    const preScores = pre.map(cand => cand.score);

    const keepIdxs = nms(preBoxes, preScores, IOU_THRESHOLD, MAX_PER_CLASS);

    for (const k of keepIdxs) {
      const box = preBoxes[k];
      detections.push({
        classId: c,
        score: preScores[k],
        box
      });
    }
  }

  detections.sort((a, b) => b.score - a.score);
  const finalDetections = detections.slice(0, MAX_TOTAL).map(det => {
    const x1 = clamp(det.box[0], 0, origW - 1);
    const y1 = clamp(det.box[1], 0, origH - 1);
    const x2 = clamp(det.box[2], 0, origW - 1);
    const y2 = clamp(det.box[3], 0, origH - 1);
    return { ...det, box: [x1, y1, x2, y2] };
  });

  drawDetections(finalDetections, origW, origH);
  setTiming(`Inference: ${(t1 - t0).toFixed(1)} ms`);
  setStatus(`Done. ${finalDetections.length} detections.`);
  runBtn.disabled = false;
}

async function setBackend(backend) {
  setStatus(`Switching backend to ${backend}...`);
  runBtn.disabled = true;
  warmupBtn.disabled = true;
  try {
    if (backend === 'wasm' && tf.wasm && tf.wasm.setWasmPaths) {
      tf.wasm.setWasmPaths('https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-backend-wasm@4.20.0/dist/');
    }
    await tf.setBackend(backend);
    await tf.ready();
  } catch (err) {
    console.warn(`${backend} backend failed, falling back to CPU.`, err);
    await tf.setBackend('cpu');
    await tf.ready();
  }
  setStatus(`Backend: ${tf.getBackend()}. ${model ? 'Model loaded.' : 'Loading model...'}`);
  runBtn.disabled = !imageLoaded || !model;
  warmupBtn.disabled = !model;
}

async function loadModel() {
  setStatus('Loading model...');
  model = await tf.loadGraphModel(MODEL_URL);
  meanTensor = tf.tensor1d(MEAN);
  stdTensor = tf.tensor1d(STD);

  const signatureClassCount = inferClassCountFromSignature(model);
  if (signatureClassCount !== null) {
    const resolved = labelsForClassCount(signatureClassCount);
    activeLabels = resolved.labels;
    console.info(`Model signature reports ${signatureClassCount} classes. Using ${resolved.source} labels.`);
  }

  setStatus(`Model loaded. Backend: ${tf.getBackend()}`);
  runBtn.disabled = !imageLoaded;
  warmupBtn.disabled = false;
}

fileInput.addEventListener('change', (e) => {
  const file = e.target.files[0];
  if (!file) return;

  const url = URL.createObjectURL(file);
  imgEl.onload = () => {
    imageLoaded = true;
    URL.revokeObjectURL(url);
    const ctx = canvas.getContext('2d');
    canvas.width = imgEl.naturalWidth;
    canvas.height = imgEl.naturalHeight;
    ctx.drawImage(imgEl, 0, 0);
    setTiming('Inference: -');
    setWarmup('Warm-up: -');
    runBtn.disabled = !model;
    setStatus('Image loaded. Click Run Detection.');
  };
  imgEl.src = url;
});

thSlider.addEventListener('input', () => {
  thVal.textContent = parseFloat(thSlider.value).toFixed(2);
});

runBtn.addEventListener('click', runDetection);

async function warmup() {
  if (!model) return;
  warmupBtn.disabled = true;
  setStatus('Warming up...');
  setWarmup('Warm-up: running...');

  const inputTensor = tf.tidy(() => tf.zeros([1, INPUT_SIZE, INPUT_SIZE, 3]));
  const scaleFactor = tf.tensor2d([[1.0, 1.0]]);
  const t0 = performance.now();
  try {
    const outputs = await model.executeAsync(
      { image: inputTensor, scale_factor: scaleFactor },
      ['output_0', 'output_1']
    );
    outputs.forEach(t => t.dispose());
  } catch (err) {
    console.error(err);
    setWarmup('Warm-up: failed');
    setStatus('Warm-up failed. Check console for details.');
    inputTensor.dispose();
    scaleFactor.dispose();
    warmupBtn.disabled = false;
    return;
  }
  const t1 = performance.now();
  inputTensor.dispose();
  scaleFactor.dispose();
  setWarmup(`Warm-up: ${(t1 - t0).toFixed(1)} ms`);
  setStatus('Warm-up done.');
  warmupBtn.disabled = false;
}

backendSelect.addEventListener('change', async () => {
  await setBackend(backendSelect.value);
});

warmupBtn.addEventListener('click', warmup);

async function init() {
  await setBackend(backendSelect.value);
  await loadModel();
}

init().catch((err) => {
  console.error(err);
  setStatus('Failed to initialize. Check console for details.');
});
