// 車牌辨識（在背景執行緒）：YOLOv9-t 找車牌 → CCT 讀字
import * as ort from '../lib/ort.wasm.bundle.min.mjs';

const url = (p) => new URL(p, import.meta.url).href;
const ALPHABET = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_';
const N = 384;
let det, ocr;

async function bytes(path, total, base, sum) {
  const res = await fetch(url(path));
  if (!res.ok) throw new Error(`${path} 載入失敗（${res.status}）`);
  const reader = res.body.getReader(), parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length;
    postMessage({ type: 'progress', value: Math.min(1, (base + got) / sum) });
  }
  const out = new Uint8Array(got);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

async function init() {
  const sizes = [14848852, 7771218, 3344292], sum = sizes[0] + sizes[1] + sizes[2];
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmBinary = (await bytes('../lib/ort-wasm-simd-threaded.wasm', sizes[0], 0, sum)).buffer;
  const opt = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
  det = await ort.InferenceSession.create(await bytes('../models/plate_detector.onnx', sizes[1], sizes[0], sum), opt);
  ocr = await ort.InferenceSession.create(await bytes('../models/plate_ocr.onnx', sizes[2], sizes[0] + sizes[1], sum), opt);
  postMessage({ type: 'ready' });
}

const detCanvas = new OffscreenCanvas(N, N), dctx = detCanvas.getContext('2d', { willReadFrequently: true });
const ocrCanvas = new OffscreenCanvas(128, 64), octx = ocrCanvas.getContext('2d', { willReadFrequently: true });
octx.imageSmoothingQuality = dctx.imageSmoothingQuality = 'high';

async function detect(bmp, minScore) {
  const W = bmp.width, H = bmp.height, r = Math.min(N / W, N / H), px = (N - W * r) / 2, py = (N - H * r) / 2;
  dctx.fillStyle = 'rgb(114,114,114)'; dctx.fillRect(0, 0, N, N);
  dctx.drawImage(bmp, px, py, W * r, H * r);
  const d = dctx.getImageData(0, 0, N, N).data, x = new Float32Array(3 * N * N), n = N * N;
  for (let i = 0; i < n; i++) { x[i] = d[i * 4] / 255; x[n + i] = d[i * 4 + 1] / 255; x[2 * n + i] = d[i * 4 + 2] / 255; }
  const res = await det.run({ [det.inputNames[0]]: new ort.Tensor('float32', x, [1, 3, N, N]) });
  const o = res[det.outputNames[0]].data, plates = [];
  for (let i = 0; i + 6 < o.length; i += 7) { // batch, x0, y0, x1, y1, class, score
    if (o[i + 6] < minScore) continue;
    const x0 = Math.max(0, (o[i + 1] - px) / r), y0 = Math.max(0, (o[i + 2] - py) / r);
    const x1 = Math.min(W, (o[i + 3] - px) / r), y1 = Math.min(H, (o[i + 4] - py) / r);
    if (x1 - x0 < 8 || y1 - y0 < 4) continue;
    const t = await read(bmp, x0, y0, x1 - x0, y1 - y0);
    plates.push({ x: x0 / W, y: y0 / H, w: (x1 - x0) / W, h: (y1 - y0) / H, score: o[i + 6], ...t });
  }
  return plates;
}

async function read(bmp, x, y, w, h) {
  octx.drawImage(bmp, x, y, w, h, 0, 0, 128, 64);
  const d = octx.getImageData(0, 0, 128, 64).data, t = new Uint8Array(128 * 64 * 3);
  for (let i = 0, j = 0; i < d.length; i += 4) { t[j++] = d[i]; t[j++] = d[i + 1]; t[j++] = d[i + 2]; }
  const res = await ocr.run({ input: new ort.Tensor('uint8', t, [1, 64, 128, 3]) }, ['plate']);
  const p = res.plate.data, L = ALPHABET.length;
  let text = '', conf = 0, n = 0;
  for (let s = 0; s < p.length / L; s++) {
    let b = 0;
    for (let c = 1; c < L; c++) if (p[s * L + c] > p[s * L + b]) b = c;
    if (ALPHABET[b] !== '_') { text += ALPHABET[b]; conf += p[s * L + b]; n++; }
  }
  return { text, conf: n ? conf / n : 0 };
}

onmessage = async ({ data }) => {
  try {
    if (data.type === 'init') await init();
    else {
      const t = performance.now(), plates = await detect(data.bitmap, data.minScore);
      data.bitmap.close();
      postMessage({ type: 'result', plates, ms: performance.now() - t });
    }
  } catch (e) { postMessage({ type: 'error', message: String(e?.message || e), during: data.type }); }
};
