import { FilesetResolver, FaceDetector, HandLandmarker, ObjectDetector } from '../lib/vision_bundle.mjs';
import { KERNELS, COLORS, applyColorMode, equalize, convolve, histogram, detectColors, rgb2hsv } from './image-ops.js';
import { createCNN } from './cnn.js';
import { stamp } from './report.js';

const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const abs = (p) => new URL(p, document.baseURI).href;
const FONT = '"Hanken Grotesk","Noto Sans TC","PingFang TC","Microsoft JhengHei",sans-serif';
const canvas = (w = 1, h = 1) => Object.assign(document.createElement('canvas'), { width: w, height: h });

// ============ 狀態 ============
const frame = canvas(960, 540), fctx = frame.getContext('2d', { willReadFrequently: true }); // 本幀原圖（已套用鏡像）
const proc = canvas(960, 540), pctx = proc.getContext('2d', { willReadFrequently: true });   // 影像處理結果
const orig = $('orig'), octx = orig.getContext('2d'), out = $('out'), xctx = out.getContext('2d');
const small = canvas(240, 135), sctx = small.getContext('2d', { willReadFrequently: true });
let W = 960, H = 540, source = { kind: 'demo' }, stream = null, paused = false;
const R = { faces: [], hands: [], objects: [], colors: [], plates: [] };                     // 各偵測器最新結果（座標 0~1）
let toastTimer = 0;
function say(t) { const s = $('toast'); s.textContent = t; s.classList.add('show'); clearTimeout(toastTimer); toastTimer = setTimeout(() => s.classList.remove('show'), 4500); }

// ============ 影像來源 ============
const video = $('video');
function setSize(sw, sh) {
  const w = Math.min(+$('res').value, Math.max(320, sw)), h = Math.round(w * sh / sw / 2) * 2;
  if (w === W && h === H && orig.width === w) return;
  W = w; H = h;
  for (const c of [frame, proc, orig, out]) { c.width = W; c.height = H; }
  small.width = 240; small.height = Math.max(2, Math.round(240 * H / W));
  clearResults();
}
function clearResults() { R.faces = []; R.hands = []; R.objects = []; R.colors = []; R.plates = []; }

const PENDING = 'camlab-start';
async function startCamera(id) {
  if (!navigator.mediaDevices?.getUserMedia) return cameraFailed('這個瀏覽器或網址不提供攝影機。請改用 HTTPS 或 localhost 開啟。');
  $('camMsg').textContent = '正在要求攝影機權限';
  try { sessionStorage.setItem(PENDING, String(Date.now())); } catch {}
  try {
    const next = await navigator.mediaDevices.getUserMedia({ audio: false, video: { ...(id ? { deviceId: { exact: id } } : {}), width: { ideal: 1280 }, height: { ideal: 720 } } });
    try { sessionStorage.removeItem(PENDING); } catch {}
    stopStream(); stream = next;
    video.src = ''; video.srcObject = stream; await video.play();
    source = { kind: 'cam' }; clearResults();
    const track = stream.getVideoTracks()[0];
    track.addEventListener('ended', () => { if (source.kind === 'cam') { toDemo(); say('攝影機已中斷，請檢查連接線後重新啟動'); } });
    await listCameras(track.getSettings().deviceId);
    $('camMsg').textContent = `使用中：${track.label || '攝影機'}（${video.videoWidth}×${video.videoHeight}）`;
    sourceUI(); warmUp();
  } catch (e) {
    const m = { NotAllowedError: '攝影機權限未開放。若剛按下「允許」，頁面會重新載入並自動啟動；否則請在 Chrome 等桌面瀏覽器開啟本頁，並允許攝影機。',
      NotFoundError: '找不到攝影機，請確認外接攝影機已接上。', NotReadableError: '攝影機正被其他程式使用，請先關閉該程式。', OverconstrainedError: '找不到所選的攝影機，請重新選擇。' };
    cameraFailed(m[e.name] || '無法啟動攝影機：' + e.message);
  }
}
function cameraFailed(t) { $('camMsg').textContent = t; say(t); }
function stopStream() { stream?.getTracks().forEach(t => t.stop()); stream = null; video.srcObject = null; }
function toDemo() { stopStream(); video.pause(); source = { kind: 'demo' }; clearResults(); $('camMsg').textContent = '攝影機未啟動，目前是內建示範畫面。'; sourceUI(); }
function sourceUI() {
  const demo = source.kind === 'demo';
  $('labStart').hidden = !demo; $('labNote').textContent = demo ? '目前是示範畫面' : '框內就是會拍下的範圍';
  $('start').hidden = !demo; $('stop').hidden = demo; $('demoNote').hidden = !demo;
}
async function listCameras(current) {
  const list = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === 'videoinput');
  $('cams').replaceChildren(...(list.length ? list : [{ deviceId: '', label: '預設攝影機' }]).map((d, i) => new Option(d.label || `攝影機 ${i + 1}`, d.deviceId)));
  if (current) $('cams').value = current;
  return list.length;
}
navigator.mediaDevices?.addEventListener?.('devicechange', async () => {
  const before = $('cams').options.length, cur = $('cams').value, n = await listCameras(cur);
  if (n > before) say('偵測到新的攝影機，可從選單切換');
});
$('start').onclick = () => startCamera($('cams').value);
$('labStart').onclick = () => startCamera($('cams').value);
$('stop').onclick = toDemo;
$('cams').onchange = () => { if (source.kind === 'cam') startCamera($('cams').value); };
$('file').onchange = async () => {
  const f = $('file').files[0]; if (!f) return;
  const u = URL.createObjectURL(f);
  try {
    if (f.type.startsWith('image/')) { const i = new Image(); i.src = u; await i.decode(); stopStream(); source = { kind: 'image', img: i }; }
    else { stopStream(); video.src = u; video.loop = true; await video.play(); source = { kind: 'file' }; }
    clearResults(); $('camMsg').textContent = `使用檔案：${f.name}`; sourceUI(); warmUp();
  } catch { say('無法開啟這個檔案，請改用 JPG、PNG、MP4 或 WebM'); }
  $('file').value = '';
};
$('pause').onclick = () => { paused = !paused; $('pause').textContent = paused ? '繼續' : '凍結畫面'; $('pause').setAttribute('aria-pressed', paused); };

function drawDemo(g, t) { // 沒有攝影機時的示範訊號：讓影像處理與顏色偵測馬上有東西可看
  const s = W / 960, grad = g.createLinearGradient(0, 0, 0, H);
  grad.addColorStop(0, '#c9cbc6'); grad.addColorStop(.62, '#e4e4df'); grad.addColorStop(.62, '#8f8d86'); grad.addColorStop(1, '#6b6963');
  g.fillStyle = grad; g.fillRect(0, 0, W, H);
  for (let i = 0; i < 11; i++) { const v = i * 25; g.fillStyle = `rgb(${v},${v},${v})`; g.fillRect(W * (.08 + i * .0764), H * .07, W * .0764, H * .1); }
  g.fillStyle = '#4a4a46'; for (let i = 0; i < 12; i++) g.fillRect(W * (.72 + i * .017), H * .3, W * .0085, H * .2);
  const ball = (x, r, c, p) => { const y = H * .82 - Math.abs(Math.sin(t / 700 + p)) * H * .42; g.fillStyle = 'rgba(0,0,0,.25)'; g.beginPath(); g.ellipse(x, H * .9, r * .9, r * .2, 0, 0, 7); g.fill(); g.fillStyle = c; g.beginPath(); g.arc(x, y, r, 0, 7); g.fill(); };
  ball(W * (.28 + .1 * Math.sin(t / 1900)), 56 * s, '#d8241c', 0);
  g.fillStyle = '#1450d8'; const bx = W * (.55 + .06 * Math.cos(t / 1500)); g.fillRect(bx - 55 * s, H * .58, 110 * s, 150 * s);
  ball(W * .83, 40 * s, '#efc400', 1.6);
}

function grabFrame(t) {
  if (source.kind === 'demo') { setSize(960, 540); drawDemo(fctx, t); return true; }
  const s = source.kind === 'image' ? source.img : video, sw = s.videoWidth || s.naturalWidth, sh = s.videoHeight || s.naturalHeight;
  if (!sw || (s === video && video.readyState < 2)) return false;
  setSize(sw, sh);
  fctx.save();
  if ($('mirror').checked) { fctx.translate(W, 0); fctx.scale(-1, 1); }
  fctx.drawImage(s, 0, 0, W, H); fctx.restore();
  return true;
}
$('mirror').onchange = () => { clearResults(); for (const s of strokes) for (const p of s.pts) p.x = 1 - p.x; };

// ============ 影像處理 ============
let mode = 'rgb', kernelKey = 'none';
const custom = { size: 3, k: [...KERNELS.custom.k], div: 1, bias: 0, abs: false, magnitude: false };
$('modes').addEventListener('change', (e) => { mode = e.target.value; });
$('kernels').replaceChildren(...Object.entries(KERNELS).map(([k, v]) => new Option(v.name, k)));
$('kernels').onchange = () => { kernelKey = $('kernels').value; loadKernel(); };
$('ksize').onchange = () => {
  const n = +$('ksize').value, old = custom.k, o = custom.size, off = (n - o) / 2;
  custom.k = Array.from({ length: n * n }, (_, i) => { const y = (i / n | 0) - off, x = i % n - off; return x >= 0 && y >= 0 && x < o && y < o ? old[y * o + x] : 0; });
  custom.size = n; markCustom(); drawGrid();
};
$('kdiv').oninput = () => { custom.div = +$('kdiv').value || 1; markCustom(); };
$('kbias').oninput = () => { custom.bias = +$('kbias').value || 0; markCustom(); };
$('kabs').onchange = () => { custom.abs = $('kabs').checked; custom.magnitude = false; markCustom(); };
function markCustom() { kernelKey = $('kernels').value = 'custom'; }
function loadKernel() {
  if (kernelKey !== 'custom') { const k = KERNELS[kernelKey]; Object.assign(custom, { size: k.size, k: [...k.k], div: k.div || 1, bias: 0, abs: !!k.abs, magnitude: !!k.magnitude }); }
  drawGrid();
}
function drawGrid() {
  $('ksize').value = custom.size; $('kdiv').value = custom.div; $('kbias').value = custom.bias; $('kabs').checked = custom.abs;
  $('kgrid').style.gridTemplateColumns = `repeat(${custom.size},minmax(0,1fr))`;
  $('kgrid').replaceChildren(...custom.k.map((v, i) => {
    const e = el('input', { type: 'number', step: 'any', value: v, ariaLabel: `卷積核第 ${(i / custom.size | 0) + 1} 列第 ${i % custom.size + 1} 欄` });
    e.oninput = () => { custom.k[i] = +e.value || 0; markCustom(); }; return e;
  }));
}
loadKernel();

let lastHist = 0;
function processTo(ctx, src, t = 0) {
  const w = src.width, h = src.height, eq = $('eq').checked, conv = kernelKey !== 'none';
  const wantHist = t && t - lastHist > 250;
  if (mode === 'rgb' && !eq && !conv && !wantHist) { ctx.drawImage(src, 0, 0); return; }
  const img = src.getContext('2d').getImageData(0, 0, w, h), d = img.data;
  const before = wantHist && histogram(d, 7);
  applyColorMode(d, mode);
  if (eq) equalize(d);
  if (conv) convolve(d, w, h, custom);
  ctx.putImageData(img, 0, 0);
  if (wantHist) { lastHist = t; drawHist(before, histogram(d, 7)); }
}
function drawHist(a, b) {
  for (const [id, h] of [['histA', a], ['histB', b]]) {
    const c = $(id), g = c.getContext('2d'), s = Float32Array.from(h).sort(), mx = s[250] * 1.3 || s[255] || 1;
    g.clearRect(0, 0, 256, 60); g.fillStyle = getComputedStyle(c).color;
    for (let i = 0; i < 256; i++) { const y = Math.min(60, h[i] / mx * 60); g.fillRect(i, 60 - y, 1, y); }
  }
}

// ============ 模型載入 ============
const status = (id, t, busy = false) => { const s = $('st-' + id); if (s) { s.textContent = t; s.classList.toggle('busy', busy); } };
async function fetchBytes(path, total, cb) {
  const res = await fetch(abs(path));
  if (!res.ok) throw new Error(`${path} 載入失敗（${res.status}）`);
  const rd = res.body.getReader(), out = new Uint8Array(total); let n = 0;
  for (;;) { const { done, value } = await rd.read(); if (done) break; out.set(value, n); n += value.length; cb?.(n / total); }
  if (n !== total) throw new Error(`${path} 下載不完整`);
  return out;
}
let fileset;
const vision = () => fileset ??= (async () => {
  // 先抓進快取才能顯示真實進度
  const b = await fetchBytes('lib/vision_wasm_internal.wasm', 13793926, p => { for (const k of ['face', 'hand', 'obj']) if (loading.has(k)) status(k, `載入引擎 ${Math.round(p * 100)}%`, true); });
  return { wasmLoaderPath: abs('lib/vision_wasm_internal.js'), wasmBinaryPath: URL.createObjectURL(new Blob([b], { type: 'application/wasm' })) };
})().catch(e => { fileset = null; throw e; });
const loading = new Set(), models = {};
function lazy(key, make, ids = [key]) {
  return models[key] ??= (async () => {
    ids.forEach(i => { loading.add(i); status(i, '準備模型', true); });
    try {
      const m = await make(p => ids.forEach(i => status(i, `下載模型 ${Math.round(p * 100)}%`, true)));
      ids.forEach(i => status(i, '就緒')); return m;
    } catch (e) { console.error(e); models[key] = null; ids.forEach(i => status(i, '載入失敗，關閉再開啟可重試')); throw e; }
    finally { ids.forEach(i => loading.delete(i)); }
  })();
}
async function mpCreate(Cls, path, size, opts, cb) {
  const fs = await vision(), bytes = await fetchBytes(path, size, cb);
  await new Promise(r => setTimeout(r, 30)); // 讓狀態文字先畫出來
  const mk = (delegate) => Cls.createFromOptions(fs, { baseOptions: { modelAssetBuffer: bytes.slice(), delegate }, ...opts });
  if (hasGPU) { try { return await mk('GPU'); } catch (e) { console.warn('GPU 初始化失敗，改用 CPU', e); } }
  return mk('CPU');
}
const hasGPU = (() => { // 軟體模擬的 WebGL 比 CPU 推論更慢
  try {
    const g = canvas().getContext('webgl2'); if (!g) return false;
    const i = g.getExtension('WEBGL_debug_renderer_info'), n = i ? g.getParameter(i.UNMASKED_RENDERER_WEBGL) : '';
    g.getExtension('WEBGL_lose_context')?.loseContext();
    return !/swiftshader|llvmpipe|software|basic render/i.test(n);
  } catch { return false; }
})();
const getFace = () => lazy('face', cb => mpCreate(FaceDetector, 'models/face_detector.tflite', 229746, { runningMode: 'IMAGE', minDetectionConfidence: .35, minSuppressionThreshold: .3 }, cb));
const getHand = () => lazy('hand', cb => mpCreate(HandLandmarker, 'models/hand_landmarker.task', 7819105, { runningMode: 'VIDEO', numHands: 2, minHandDetectionConfidence: .5, minTrackingConfidence: .5 }, cb));
const getObj = () => { const q = $('hq').checked; return lazy(q ? 'obj2' : 'obj0', cb => mpCreate(ObjectDetector, q ? 'models/efficientdet_lite2.tflite' : 'models/efficientdet_lite0.tflite', q ? 12138859 : 7254339, { runningMode: 'IMAGE', scoreThreshold: .25, maxResults: 40 }, cb), ['obj', 'people']); };
let ready = {}; // 已可同步使用的模型
async function need(key, get) { try { ready[key] = await get(); } catch {} }
function warmUp() { need('face', getFace); if ($('on-obj').checked || $('on-people').checked) need('obj', getObj); if ($('on-hand').checked || $('on-draw').checked) need('hand', getHand); if ($('on-alpr').checked) startALPR(); }

// ============ 人臉 ============
const iou = (a, b) => { const x = Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x)), y = Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y)), i = x * y; return { iou: i / (a.w * a.h + b.w * b.h - i), cover: i / Math.min(a.w * a.h, b.w * b.h) }; };
function mergeFaces(list) {
  const out = [];
  for (const f of [...list].sort((a, b) => b.score - a.score)) if (!out.some(o => { const q = iou(o, f); return q.iou > .3 || q.cover > .6; })) out.push(f);
  return out;
}
const cropC = canvas(320, 320), cctx = cropC.getContext('2d', { willReadFrequently: true });
// 在 src 的一塊區域（像素）找臉；模型只擅長大臉，所以遠處的臉要靠切塊放大
function facesIn(det, src, x, y, w, h, min = .35) {
  const SW = src.width, SH = src.height;
  let img = src;
  if (w !== SW || h !== SH) {
    const s = 320 / Math.max(w, h); cropC.width = Math.max(8, w * s | 0); cropC.height = Math.max(8, h * s | 0);
    cctx.drawImage(src, x, y, w, h, 0, 0, cropC.width, cropC.height); img = cropC;
  }
  return det.detect(img).detections.filter(d => (d.categories[0]?.score ?? 0) >= min).map(d => {
    const b = d.boundingBox, kx = w / img.width, ky = h / img.height, k = d.keypoints || [];
    const eye = (i) => k[i] && { x: x + k[i].x * w, y: y + k[i].y * h }, a = eye(0), c = eye(1);
    let roll = 0; if (a && c) { const [l, r] = a.x < c.x ? [a, c] : [c, a]; roll = Math.atan2(r.y - l.y, r.x - l.x); }
    return { x: (x + b.originX * kx) / SW, y: (y + b.originY * ky) / SH, w: b.width * kx / SW, h: b.height * ky / SH, score: d.categories[0].score, roll };
  });
}
// 複核：以候選框為中心再裁切放大兩次。真臉換了裁切仍是高分，背景雜訊則會掉分
function verifyFaces(det, src, list, min) {
  const w = src.width, h = src.height, uniq = [];
  for (const f of [...list].sort((a, b) => b.score - a.score)) if (!uniq.some(o => iou(o, f).iou > .5)) uniq.push(f);
  return uniq.filter(f => {
    if (f.score >= .85) return true;
    const cx = f.x + f.w / 2, cy = f.y + f.h / 2, size = Math.max(f.w * w, f.h * h);
    for (const m of [3, 2]) {
      const s = size * m, x = Math.max(0, cx * w - s / 2), y = Math.max(0, cy * h - s / 2);
      const hit = facesIn(det, src, x, y, Math.min(s, w - x), Math.min(s, h - y)).filter(q => Math.abs(q.x + q.w / 2 - cx) < f.w * .4 && Math.abs(q.y + q.h / 2 - cy) < f.h * .4);
      f.score = Math.max(f.score, ...hit.map(q => q.score * (q.score >= min ? 1 : 0)));
      if (hit.some(q => q.score >= min)) return true;
    }
    return false;
  });
}
const grid = (n, s) => Array.from({ length: n * n }, (_, i) => [(i % n) * (1 - s) / (n - 1), (i / n | 0) * (1 - s) / (n - 1), s, s]);
const TILES = [...grid(2, .6), ...grid(3, .42)];
let tileN = 0;
function liveFaces(now) {
  const det = ready.face, cur = verifyFaces(det, frame, facesIn(det, frame, 0, 0, W, H, .4), .66);
  for (const f of R.faces) { // 追蹤：上一幀的每張臉就地放大再找，遠處小臉也能每幀更新
    if (cur.some(c => iou(c, f).cover > .4)) continue;
    const s = Math.max(f.w * W, f.h * H) * 3, x = Math.max(0, (f.x + f.w / 2) * W - s / 2), y = Math.max(0, (f.y + f.h / 2) * H - s / 2);
    const hit = facesIn(det, frame, x, y, Math.min(s, W - x), Math.min(s, H - y), .55).sort((a, b) => b.score - a.score)[0];
    if (hit) cur.push(hit);
  }
  for (let n = 0; n < 2; n++) { // 每幀輪流掃 2 個切塊，找新出現的小臉
    const q = TILES[tileN++ % TILES.length];
    cur.push(...verifyFaces(det, frame, facesIn(det, frame, q[0] * W, q[1] * H, q[2] * W, q[3] * H), .66));
  }
  const now2 = mergeFaces(cur);
  // 短暫漏偵測時保留舊框 500ms，避免馬賽克閃爍而露臉
  const held = R.faces.filter(o => now - o.seen < 500 && !now2.some(f => iou(o, f).cover > .3));
  R.faces = [...now2.map(f => ({ ...f, seen: now })), ...held];
}
// 被畫面邊緣切掉一半的臉，模型通常認不出來。把四周以鏡射延伸，半張臉就會補成整張臉
function edgeFaces(det, src) {
  const w = src.width, h = src.height, p = Math.round(Math.min(w, h) * .45), E = canvas(w + 2 * p, h + 2 * p), g = E.getContext('2d', { willReadFrequently: true });
  for (const i of [-1, 0, 1]) for (const j of [-1, 0, 1]) {
    g.setTransform(i ? -1 : 1, 0, 0, j ? -1 : 1, p + (i ? (i < 0 ? 0 : 2 * w) : 0), p + (j ? (j < 0 ? 0 : 2 * h) : 0)); g.drawImage(src, 0, 0);
  }
  const all = [];
  for (const size of [p * 1.9, p * 1.1]) { // 沿著四邊掃描，視窗中心落在邊線上
    const nx = Math.ceil(w / (size * .45)), ny = Math.ceil(h / (size * .45)), at = (cx, cy) => {
      const x = Math.max(0, p + cx - size / 2), y = Math.max(0, p + cy - size / 2);
      all.push(...facesIn(det, E, x, y, Math.min(size, E.width - x), Math.min(size, E.height - y)));
    };
    for (let i = 0; i <= ny; i++) { at(0, h * i / ny); at(w, h * i / ny); }
    for (let i = 1; i < nx; i++) { at(w * i / nx, 0); at(w * i / nx, h); }
  }
  return verifyFaces(det, E, all, .6).map(f => { // 換回原圖座標，只留畫面內的部分
    f = { ...f, x: f.x - f.w * .15, y: f.y - f.h * .15, w: f.w * 1.3, h: f.h * 1.3 }; // 裁切後的框會偏小，先放寬
    const x0 = Math.max(0, (f.x * E.width - p) / w), y0 = Math.max(0, (f.y * E.height - p) / h), x1 = Math.min(1, ((f.x + f.w) * E.width - p) / w), y1 = Math.min(1, ((f.y + f.h) * E.height - p) / h);
    return { ...f, x: x0, y: y0, w: x1 - x0, h: y1 - y0, roll: 0 };
  }).filter(f => f.w * w > 4 && f.h * h > 4);
}
function strictFaces(det, src, people) { // 存檔用：整張＋2×2＋3×3 重疊切塊＋每個人的上半身放大
  const w = src.width, h = src.height, all = [...facesIn(det, src, 0, 0, w, h)];
  for (const q of TILES) all.push(...facesIn(det, src, q[0] * w, q[1] * h, q[2] * w, q[3] * h));
  for (const p of people) { const x = Math.max(0, p.x * w), y = Math.max(0, p.y * h - p.h * h * .05), pw = Math.min(w - x, p.w * w), ph = Math.min(h - y, Math.max(pw, p.h * h * .4)); if (pw > 12 && ph > 12) all.push(...facesIn(det, src, x, y, pw, ph)); }
  return mergeFaces([...verifyFaces(det, src, all, .65), ...edgeFaces(det, src)]); // 門檻比即時畫面低：寧可多遮
}
function grow(f, w, h) { // 擴大到包含額頭、下巴與耳朵，回傳像素框
  const fw = f.w * w, fh = f.h * h, x = Math.max(0, Math.floor(f.x * w - fw * .2)), y = Math.max(0, Math.floor(f.y * h - fh * .4));
  return { x, y, w: Math.min(w - x, Math.ceil(fw * 1.4)), h: Math.min(h - y, Math.ceil(fh * 1.6)) };
}
const mz = canvas(8, 8), mctx = mz.getContext('2d');
function mosaic(ctx, f, blocks = 8) {
  const b = grow(f, ctx.canvas.width, ctx.canvas.height); if (b.w < 1 || b.h < 1) return;
  const n = Math.max(1, Math.min(blocks, b.w / 4 | 0)), m = Math.max(1, Math.round(n * b.h / b.w));
  mz.width = n; mz.height = m; mctx.imageSmoothingQuality = 'high';
  mctx.drawImage(ctx.canvas, b.x, b.y, b.w, b.h, 0, 0, n, m);
  ctx.save(); ctx.imageSmoothingEnabled = false; ctx.drawImage(mz, 0, 0, n, m, b.x, b.y, b.w, b.h); ctx.restore();
}

// ---------- 貼圖（自繪向量圖，座標以 100×100 為準） ----------
const circ = (g, x, y, r, c) => { g.fillStyle = c; g.beginPath(); g.arc(x, y, r, 0, 7); g.fill(); };
const poly = (g, c, ...p) => { g.fillStyle = c; g.beginPath(); for (let i = 0; i < p.length; i += 2) g.lineTo(p[i], p[i + 1]); g.closePath(); g.fill(); };
const arc = (g, x, y, r, a, b, c, w) => { g.strokeStyle = c; g.lineWidth = w; g.lineCap = 'round'; g.beginPath(); g.arc(x, y, r, a, b); g.stroke(); };
const STICKERS = {
  smile: ['笑臉', g => { circ(g, 50, 52, 47, '#ffd400'); circ(g, 34, 44, 6, '#222'); circ(g, 66, 44, 6, '#222'); arc(g, 50, 54, 22, .3, 2.84, '#222', 5); circ(g, 22, 58, 7, '#ff9a6b'); circ(g, 78, 58, 7, '#ff9a6b'); }],
  cat: ['貓咪', g => { poly(g, '#e88b2e', 6, 44, 14, 0, 46, 18); poly(g, '#e88b2e', 94, 44, 86, 0, 54, 18); poly(g, '#ffc9b0', 14, 32, 18, 10, 34, 20); poly(g, '#ffc9b0', 86, 32, 82, 10, 66, 20); circ(g, 50, 56, 44, '#e88b2e'); circ(g, 38, 70, 15, '#fff3e2'); circ(g, 62, 70, 15, '#fff3e2'); circ(g, 32, 48, 7, '#1c1c1c'); circ(g, 68, 48, 7, '#1c1c1c'); circ(g, 34, 46, 2.2, '#fff'); circ(g, 70, 46, 2.2, '#fff'); poly(g, '#d2555a', 44, 60, 56, 60, 50, 67); arc(g, 44, 69, 6, 0, 3, '#1c1c1c', 2.5); arc(g, 56, 69, 6, .14, 3.14, '#1c1c1c', 2.5); }],
  bear: ['小熊', g => { circ(g, 17, 20, 16, '#7a4a28'); circ(g, 83, 20, 16, '#7a4a28'); circ(g, 17, 20, 8, '#d9a679'); circ(g, 83, 20, 8, '#d9a679'); circ(g, 50, 54, 45, '#7a4a28'); circ(g, 50, 70, 20, '#d9a679'); circ(g, 32, 46, 5.5, '#161616'); circ(g, 68, 46, 5.5, '#161616'); g.fillStyle = '#161616'; g.beginPath(); g.ellipse(50, 62, 8, 5.5, 0, 0, 7); g.fill(); arc(g, 50, 70, 8, .4, 2.74, '#161616', 3); }],
  robot: ['機器人', g => { g.fillStyle = '#8b9196'; g.fillRect(46, -2, 8, 14); circ(g, 50, 0, 7, '#d8241c'); g.fillRect(0, 40, 100, 24); g.fillStyle = '#c9ced2'; g.beginPath(); g.roundRect(6, 10, 88, 88, 14); g.fill(); g.fillStyle = '#23282c'; g.beginPath(); g.roundRect(16, 30, 68, 26, 10); g.fill(); circ(g, 34, 43, 8, '#5fe0ff'); circ(g, 66, 43, 8, '#5fe0ff'); g.fillStyle = '#23282c'; for (let i = 0; i < 5; i++) g.fillRect(27 + i * 10, 72, 6, 14); }],
};
let stickerKey = 'cat', userSticker = null;
function drawSticker(ctx, f) {
  const w = ctx.canvas.width, h = ctx.canvas.height, b = grow(f, w, h), s = Math.max(b.w, b.h) * 1.12;
  const cx = (f.x + f.w / 2) * w, cy = (f.y + f.h * .42) * h;
  ctx.save(); ctx.translate(cx, cy); ctx.rotate(f.roll || 0);
  if (stickerKey === 'user' && userSticker) { const k = s / Math.min(userSticker.width, userSticker.height); ctx.drawImage(userSticker, -userSticker.width * k / 2, -userSticker.height * k / 2, userSticker.width * k, userSticker.height * k); }
  else { ctx.scale(s / 100, s / 100); ctx.translate(-50, -52); (STICKERS[stickerKey] || STICKERS.cat)[1](ctx); }
  ctx.restore();
}
function pickSticker(k) { stickerKey = k; for (const b of $('stickers').querySelectorAll('button')) b.setAttribute('aria-pressed', b.dataset.k === k); setFaceMode('sticker'); }
for (const [k, [name, draw]] of Object.entries(STICKERS)) {
  const c = canvas(112, 112), g = c.getContext('2d'); g.scale(1, 1); g.translate(8, 10); g.scale(.96, .96); draw(g);
  const b = el('button', { type: 'button', className: 'stk', title: name, ariaLabel: `貼圖：${name}` }, c); b.dataset.k = k; b.onclick = () => pickSticker(k); $('stickers').append(b);
}
$('stkFile').onchange = async () => {
  const f = $('stkFile').files[0]; if (!f) return;
  try { userSticker = await createImageBitmap(f); let b = $('stickers').querySelector('[data-k=user]'); if (!b) { b = el('button', { type: 'button', className: 'stk', title: '自訂貼圖', ariaLabel: '自訂貼圖' }); b.dataset.k = 'user'; b.onclick = () => pickSticker('user'); $('stickers').append(b); }
    const c = canvas(112, 112), k = 112 / Math.max(userSticker.width, userSticker.height); c.getContext('2d').drawImage(userSticker, 56 - userSticker.width * k / 2, 56 - userSticker.height * k / 2, userSticker.width * k, userSticker.height * k); b.replaceChildren(c); pickSticker('user'); }
  catch { say('無法讀取這張圖片'); }
  $('stkFile').value = '';
};
const faceMode = () => document.querySelector('[name=faceMode]:checked').value;
function setFaceMode(v) { const r = document.querySelector(`[name=faceMode][value=${v}]`); if (r) r.checked = true; }

// ============ 手勢 ============
const BONES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
const FINGER = ['#d8241c', '#f0a000', '#00a05a', '#0a8cff', '#b04ae0'];
function readHand(lm, aspect) {
  const d = (a, b) => Math.hypot((lm[a].x - lm[b].x) * aspect, lm[a].y - lm[b].y, (lm[a].z - lm[b].z) * aspect * .5);
  // 指尖比第二關節離手腕更遠＝伸直
  const up = [d(4, 17) > d(3, 17) * 1.12 && d(4, 5) > d(3, 5) * .95, ...[8, 12, 16, 20].map(t => d(t, 0) > d(t - 2, 0) * 1.12)];
  const [, i, m, r, p] = up, n = i + m + r + p;
  const sign = n === 0 ? '石頭' : i && m && !r && !p ? '剪刀' : n === 4 ? '布' : '';
  return { up, sign, pointing: i && !m && !r && !p };
}
const votes = {};
function detectHands(now) {
  const res = ready.hand.detectForVideo(frame, now), seen = new Set();
  R.hands = res.landmarks.map((lm, i) => {
    const h = readHand(lm, W / H), key = i; seen.add(String(key));
    const v = (votes[key] ??= []); v.push(h.sign); if (v.length > 5) v.shift();
    const best = [...new Set(v)].sort((a, b) => v.filter(q => q === b).length - v.filter(q => q === a).length)[0];
    return { lm, ...h, sign: best };
  });
  for (const k in votes) if (!seen.has(k)) delete votes[k];
  if ($('on-hand').checked) handReadout();
  if ($('on-draw').checked) airDraw(now);
}
function handReadout() {
  const s = R.hands.map(h => h.sign || '其他手勢');
  let t = s.length ? s.join('、') : '沒有看到手';
  if (R.hands.length === 2 && R.hands.every(h => h.sign)) {
    const [a, b] = [...R.hands].sort((p, q) => p.lm[0].x - q.lm[0].x), beat = { 剪刀: '布', 布: '石頭', 石頭: '剪刀' };
    t = `左 ${a.sign}、右 ${b.sign}：` + (a.sign === b.sign ? '平手' : beat[a.sign] === b.sign ? '左邊贏' : '右邊贏');
  }
  $('out-hand').textContent = t;
}

// ============ 空中畫圖 ============
const strokes = []; let pen = null, lastPoint = 0, tip = null;
function airDraw(now) {
  const h = R.hands.find(q => q.pointing);
  if (!h) { tip = R.hands[0] ? { ...R.hands[0].lm[8], down: false } : null; if (pen && now - lastPoint > 180) pen = null; $('out-draw').textContent = R.hands.length ? '提筆中，只伸出食指即可下筆' : '沒有看到手'; return; }
  const p = h.lm[8]; lastPoint = now;
  if (!pen) { pen = { color: $('penColor').value, size: +$('penSize').value / 960, pts: [{ x: p.x, y: p.y }] }; strokes.push(pen); }
  const l = pen.pts.at(-1), dist = Math.hypot(p.x - l.x, p.y - l.y), k = Math.min(.85, .35 + dist * 8); // 慢速時多平滑，快速時少延遲
  const q = { x: l.x + (p.x - l.x) * k, y: l.y + (p.y - l.y) * k };
  if (dist > .003) pen.pts.push(q);
  tip = { ...q, down: true }; $('out-draw').textContent = `下筆中，共 ${strokes.length} 筆`;
}
$('undo').onclick = () => { strokes.pop(); pen = null; };
$('clear').onclick = () => { strokes.length = 0; pen = null; };
$('penSize').oninput = () => { $('penSizeV').textContent = $('penSize').value; };
function drawStrokes(g, w, h) {
  g.lineCap = g.lineJoin = 'round';
  for (const s of strokes) {
    g.strokeStyle = g.fillStyle = s.color; g.lineWidth = s.size * w; g.beginPath();
    const p = s.pts; g.moveTo(p[0].x * w, p[0].y * h);
    if (p.length === 1) { g.arc(p[0].x * w, p[0].y * h, s.size * w / 2, 0, 7); g.fill(); continue; }
    for (let i = 1; i < p.length - 1; i++) g.quadraticCurveTo(p[i].x * w, p[i].y * h, (p[i].x + p[i + 1].x) / 2 * w, (p[i].y + p[i + 1].y) / 2 * h);
    g.lineTo(p.at(-1).x * w, p.at(-1).y * h); g.stroke();
  }
}

// ============ 物件與人數 ============
const ZH = { person: '人', bicycle: '腳踏車', car: '汽車', motorcycle: '機車', airplane: '飛機', bus: '公車', train: '火車', truck: '卡車', boat: '船', 'traffic light': '紅綠燈', 'fire hydrant': '消防栓', 'stop sign': '停止標誌', 'parking meter': '停車收費器', bench: '長椅', bird: '鳥', cat: '貓', dog: '狗', horse: '馬', sheep: '羊', cow: '牛', elephant: '大象', bear: '熊', zebra: '斑馬', giraffe: '長頸鹿', backpack: '背包', umbrella: '雨傘', handbag: '手提包', tie: '領帶', suitcase: '行李箱', frisbee: '飛盤', skis: '滑雪板', snowboard: '單板滑雪板', 'sports ball': '球', kite: '風箏', 'baseball bat': '球棒', 'baseball glove': '棒球手套', skateboard: '滑板', surfboard: '衝浪板', 'tennis racket': '網球拍', bottle: '瓶子', 'wine glass': '酒杯', cup: '杯子', fork: '叉子', knife: '刀子', spoon: '湯匙', bowl: '碗', banana: '香蕉', apple: '蘋果', sandwich: '三明治', orange: '柳橙', broccoli: '花椰菜', carrot: '紅蘿蔔', 'hot dog': '熱狗', pizza: '披薩', donut: '甜甜圈', cake: '蛋糕', chair: '椅子', couch: '沙發', 'potted plant': '盆栽', bed: '床', 'dining table': '餐桌', toilet: '馬桶', tv: '電視', laptop: '筆電', mouse: '滑鼠', remote: '遙控器', keyboard: '鍵盤', 'cell phone': '手機', microwave: '微波爐', oven: '烤箱', toaster: '烤麵包機', sink: '水槽', refrigerator: '冰箱', book: '書', clock: '時鐘', vase: '花瓶', scissors: '剪刀', 'teddy bear': '泰迪熊', 'hair drier': '吹風機', toothbrush: '牙刷' };
const QUICK = ['car', 'motorcycle', 'bicycle', 'bus', 'truck', 'horse', 'dog', 'cat', 'bird'], picked = new Set(), hue = {};
Object.keys(ZH).forEach((k, i) => { hue[k] = `hsl(${i * 137.5 % 360} 75% 38%)`; });
for (const k of [...QUICK, ...Object.keys(ZH).filter(k => !QUICK.includes(k))]) {
  const b = el('button', { type: 'button', className: 'chip', textContent: ZH[k] }); b.setAttribute('aria-pressed', 'false');
  b.onclick = () => { picked.has(k) ? picked.delete(k) : picked.add(k); b.setAttribute('aria-pressed', picked.has(k)); pickedNote(); };
  (QUICK.includes(k) ? $('quick') : $('more')).append(b);
}
const pickedNote = () => { $('pickNote').textContent = picked.size ? `只框選：${[...picked].map(k => ZH[k]).join('、')}` : '未選類別時，框選全部 80 類。'; };
$('pickNone').onclick = () => { picked.clear(); document.querySelectorAll('#quick .chip,#more .chip').forEach(b => b.setAttribute('aria-pressed', 'false')); pickedNote(); };
const toBoxes = (det, src) => det.detect(src).detections.map(d => ({ cls: d.categories[0].categoryName, score: d.categories[0].score, x: Math.max(0, d.boundingBox.originX / src.width), y: Math.max(0, d.boundingBox.originY / src.height), w: d.boundingBox.width / src.width, h: d.boundingBox.height / src.height }));
const minScore = () => +$('conf').value / 100;
const people = () => R.objects.filter(o => o.cls === 'person' && o.score >= minScore());
const wanted = () => R.objects.filter(o => o.score >= minScore() && (!picked.size || picked.has(o.cls)));
function detectObjects() {
  R.objects = toBoxes(ready.obj, frame);
  if ($('on-people').checked) $('out-people').textContent = `${people().length} 人`;
  if ($('on-obj').checked) { const c = {}; for (const o of wanted()) c[o.cls] = (c[o.cls] || 0) + 1; $('out-obj').textContent = Object.entries(c).map(([k, n]) => `${ZH[k] || k} ${n}`).join('、') || '沒有符合的物件'; }
}
$('conf').oninput = () => { $('confV').textContent = $('conf').value + '%'; };
$('hq').onchange = () => { ready.obj = null; if ($('on-obj').checked || $('on-people').checked) need('obj', getObj); };

// ============ 車牌 ============
let alpr = null, alprReady = false, alprBusy = false, alprMirror = false; const tally = new Map();
function startALPR() {
  if (alpr) return;
  status('alpr', '準備模型', true);
  try { alpr = new Worker(abs('js/alpr-worker.js'), { type: 'module' }); } catch (e) { status('alpr', '無法啟動：' + e.message); return; }
  const fail = (m) => { status('alpr', '載入失敗，關閉再開啟可重試'); console.error(m); alpr?.terminate(); alpr = null; alprReady = alprBusy = false; };
  alpr.onerror = (e) => fail(e.message || 'worker error');
  alpr.onmessage = ({ data }) => {
    if (data.type === 'progress') status('alpr', `下載模型 ${Math.round(data.value * 100)}%`, true);
    else if (data.type === 'ready') { alprReady = true; status('alpr', '就緒'); }
    else if (data.type === 'error') { if (data.during === 'init') fail(data.message); else { alprBusy = false; console.error(data.message); } }
    else { alprBusy = false; onPlates(data); }
  };
  alpr.postMessage({ type: 'init' });
}
async function sendPlateFrame() { // 用攝影機原始解析度，且不鏡像
  const s = source.kind === 'cam' || source.kind === 'file' ? video : source.kind === 'image' ? source.img : null;
  if (!s) return;
  alprBusy = true; alprMirror = $('mirror').checked;
  try { const bitmap = await createImageBitmap(s); alpr.postMessage({ type: 'frame', bitmap, minScore: .4 }, [bitmap]); } catch { alprBusy = false; }
}
function formatPlate(t) { // 台灣常見編排補上連字號
  const m = t.match(/^([A-Z]{3})(\d{3,4})$/) || t.match(/^(\d{3,4})([A-Z]{2,3})$/) || t.match(/^([A-Z]{2})(\d{4})$/) || t.match(/^([A-Z]\d|\d[A-Z])(\d{4})$/) || t.match(/^(\d{4})([A-Z]\d|\d[A-Z])$/);
  return m && $('dash').checked ? `${m[1]}-${m[2]}` : t;
}
function onPlates({ plates, ms }) {
  if (!$('on-alpr').checked) return;
  R.plates = plates.map(p => ({ ...p, x: alprMirror ? 1 - p.x - p.w : p.x, ok: p.text.length >= 4 && p.conf >= .7 }));
  const good = R.plates.filter(p => p.ok);
  $('out-alpr').textContent = good.length ? good.map(p => formatPlate(p.text)).join('、') : R.plates.length ? '有車牌，但字太小或太模糊' : '沒有看到車牌';
  status('alpr', `就緒，每次 ${Math.round(ms)} ms`);
  for (const p of good) { // 同一號碼連續讀到 3 次才列入紀錄，減少誤讀
    const r = tally.get(p.text) || { n: 0 }; r.n++; r.conf = Math.max(r.conf || 0, p.conf); r.at = new Date(); tally.set(p.text, r);
  }
  if (tally.size > 200) tally.delete(tally.keys().next().value);
  const rows = [...tally].filter(([, r]) => r.n >= 3).sort((a, b) => b[1].at - a[1].at).slice(0, 6);
  $('plateLog').replaceChildren(...rows.map(([t, r]) => el('li', {}, el('b', { textContent: formatPlate(t) }), el('span', { textContent: `${r.at.toLocaleTimeString('zh-TW', { hour12: false })}，信心 ${Math.round(r.conf * 100)}%` }))));
}
$('plateClear').onclick = () => { tally.clear(); $('plateLog').replaceChildren(); };

// ============ 顏色 ============
const colorOn = new Set(['red', 'blue']), customColors = []; let picking = false;
for (const [k, c] of Object.entries(COLORS)) {
  const b = el('button', { type: 'button', className: 'chip sw' }, el('i', { style: `background:${c.css}` }), c.name);
  b.setAttribute('aria-pressed', colorOn.has(k)); b.onclick = () => { colorOn.has(k) ? colorOn.delete(k) : colorOn.add(k); b.setAttribute('aria-pressed', colorOn.has(k)); }; $('swatches').append(b);
}
const activeColors = () => [...[...colorOn].map(k => COLORS[k]), ...customColors];
function detectCol() {
  sctx.drawImage(frame, 0, 0, small.width, small.height);
  R.colors = detectColors(sctx.getImageData(0, 0, small.width, small.height), activeColors(), { minArea: +$('minArea').value / 1000, tol: +$('tol').value });
  const c = new Map(); for (const r of R.colors) c.set(r.color.name, (c.get(r.color.name) || 0) + 1);
  $('out-color').textContent = [...c].map(([k, n]) => `${k} ${n}`).join('、') || (activeColors().length ? '沒有找到所選顏色' : '請先選顏色');
}
$('minArea').oninput = () => { $('minAreaV').textContent = (+$('minArea').value / 10).toFixed(1) + '%'; };
$('tol').oninput = () => { $('tolV').textContent = '±' + $('tol').value + '°'; };
$('pick').onclick = () => { picking = !picking; $('pick').setAttribute('aria-pressed', picking); orig.classList.toggle('picking', picking); if (picking) say('點一下「原圖」上的顏色'); };
orig.addEventListener('click', (e) => {
  if (!picking) return;
  const b = orig.getBoundingClientRect(), x = Math.min(W - 7, Math.max(0, (e.clientX - b.left) / b.width * W - 3 | 0)), y = Math.min(H - 7, Math.max(0, (e.clientY - b.top) / b.height * H - 3 | 0));
  const d = fctx.getImageData(x, y, 7, 7).data; let r = 0, g = 0, q = 0; for (let i = 0; i < d.length; i += 4) { r += d[i]; g += d[i + 1]; q += d[i + 2]; }
  [r, g, q] = [r, g, q].map(v => Math.round(v / 49));
  const n = 1 + Math.max(0, ...customColors.map(c => c.n)), c = { n, name: `自訂 ${n}`, css: `rgb(${r},${g},${q})`, hsv: rgb2hsv(r, g, q) }; customColors.push(c);
  const chip = el('button', { type: 'button', className: 'chip sw', title: '按一下移除' }, el('i', { style: `background:${c.css}` }), `${c.name} ✕`); chip.setAttribute('aria-pressed', 'true');
  chip.onclick = () => { customColors.splice(customColors.indexOf(c), 1); chip.remove(); }; $('swatches').append(chip);
  $('on-color').checked = true; $('on-color').dispatchEvent(new Event('change')); $('pick').click();
});

// ============ CNN ============
let tfLoading;
const loadTF = () => tfLoading ??= new Promise((ok, no) => { const s = el('script', { src: abs('lib/tf.min.js') }); s.onload = ok; s.onerror = () => { tfLoading = null; no(new Error('TensorFlow.js 載入失敗')); }; document.head.append(s); }).then(async () => { await tf.ready(); });
const roiRect = () => { const s = Math.min(W, H) * .72; return [(W - s) / 2, (H - s) / 2, s]; };
const cnn = createCNN({ say, loadTF, deliver, anonymize: (c) => anonymize(c), grabROI: (ctx, S) => { const [x, y, s] = roiRect(); ctx.imageSmoothingQuality = 'high'; ctx.drawImage(frame, x, y, s, s, 0, 0, S, S); } });

// ============ 繪製標註 ============
function box(g, b, color, label, w, h) {
  const k = Math.max(.6, w / 960), x = b.x * w, y = b.y * h, bw = b.w * w, bh = b.h * h;
  g.lineWidth = 3 * k; g.strokeStyle = color; g.strokeRect(x, y, bw, bh);
  if (!label) return;
  g.font = `600 ${17 * k}px ${FONT}`; const tw = g.measureText(label).width + 12 * k, th = 25 * k, ty = y - th < 0 ? y : y - th, tx = Math.max(0, Math.min(x - 1.5 * k, w - tw));
  g.fillStyle = color; g.fillRect(tx, ty, tw, th); g.fillStyle = /ffffff|f2cc00/.test(color) ? '#111' : '#fff'; g.textBaseline = 'middle'; g.fillText(label, tx + 6 * k, ty + th / 2 + k);
}
function drawOverlay(g, faces, live) {
  const w = g.canvas.width, h = g.canvas.height, k = Math.max(.6, w / 960);
  if ($('on-face').checked && faceMode() === 'sticker') for (const f of faces) drawSticker(g, f);
  if ($('on-face').checked && $('faceBox').checked) for (const f of faces) box(g, f, '#111111', '人臉', w, h);
  if ($('on-color').checked) for (const c of R.colors) box(g, c, c.color.css.startsWith('rgb') ? '#111111' : c.color.css, c.color.name, w, h);
  if ($('on-obj').checked) for (const o of wanted()) if (!(o.cls === 'person' && $('on-people').checked)) box(g, o, hue[o.cls] || '#111', `${ZH[o.cls] || o.cls} ${Math.round(o.score * 100)}%`, w, h);
  if ($('on-people').checked) { people().sort((a, b) => a.x - b.x).forEach((p, i) => box(g, p, '#0a5cff', `第 ${i + 1} 人`, w, h)); }
  if ($('on-alpr').checked) for (const p of R.plates) box(g, p, p.ok ? '#00854a' : '#777777', p.ok ? formatPlate(p.text) : '看不清楚', w, h);
  if ($('on-draw').checked) drawStrokes(g, w, h);
  if ($('on-hand').checked || $('on-draw').checked) for (const hd of R.hands) {
    if ($('on-hand').checked) {
      g.lineCap = 'round';
      for (const [a, b] of BONES) { const f = b < 5 ? 0 : (b - 1) / 4 | 0; g.strokeStyle = a === 0 || (a % 4 === 1 && b % 4 === 1) ? '#ffffff' : FINGER[f]; g.lineWidth = 5 * k; g.beginPath(); g.moveTo(hd.lm[a].x * w, hd.lm[a].y * h); g.lineTo(hd.lm[b].x * w, hd.lm[b].y * h); g.stroke(); }
      hd.lm.forEach((p, i) => { circ(g, p.x * w, p.y * h, 6 * k, '#fff'); circ(g, p.x * w, p.y * h, 4 * k, i ? FINGER[(i - 1) / 4 | 0] : '#111'); });
      const xs = hd.lm.map(p => p.x), ys = hd.lm.map(p => p.y), x = Math.min(...xs), y = Math.min(...ys);
      if (hd.sign) { g.font = `700 ${34 * k}px ${FONT}`; const tw = g.measureText(hd.sign).width + 24 * k, tx = Math.min(w - tw, Math.max(0, x * w)), ty = Math.max(0, y * h - 62 * k); g.fillStyle = '#ffe600'; g.fillRect(tx, ty, tw, 46 * k); g.fillStyle = '#111'; g.textBaseline = 'middle'; g.fillText(hd.sign, tx + 12 * k, ty + 24 * k); }
    }
  }
  if (live && $('on-draw').checked && tip) { g.lineWidth = 3 * k; g.strokeStyle = '#fff'; g.beginPath(); g.arc(tip.x * w, tip.y * h, 13 * k, 0, 7); g.stroke(); if (tip.down) circ(g, tip.x * w, tip.y * h, 8 * k, $('penColor').value); }
  if (live && $('cnnRoi').checked) {
    const [x, y, s] = roiRect(); g.setLineDash([12 * k, 8 * k]); g.lineWidth = 3 * k; g.strokeStyle = '#ffe600'; g.strokeRect(x, y, s, s); g.setLineDash([]);
  }
  if ($('cnnOn').checked && cnn.ready && cnn.top) { const [x, y, s] = roiRect(); box(g, { x: x / W, y: (y + s) / H, w: 0, h: 0 }, cnn.top.color, `${cnn.top.name} ${Math.round(cnn.top.p * 100)}%`, w, h); }
}

// 訓練區自己的拍攝畫面：直接複製「處理後」，並固定顯示取樣框
const lab = $('labView'), lctx = lab.getContext('2d'); let labSeen = false;
const labIO = new IntersectionObserver(e => { labSeen = e.at(-1).isIntersecting; }); labIO.observe($('cnn'));
function drawLab() {
  if (lab.width !== W || lab.height !== H) { lab.width = W; lab.height = H; }
  lctx.drawImage(out, 0, 0);
  const [x, y, s] = roiRect(), k = Math.max(.6, W / 960);
  lctx.fillStyle = 'rgba(0,0,0,.45)'; lctx.beginPath(); lctx.rect(0, 0, W, H); lctx.rect(x, y, s, s); lctx.fill('evenodd');
  lctx.lineWidth = 4 * k; lctx.strokeStyle = '#ffe600'; lctx.strokeRect(x, y, s, s);
}

// ============ 主迴圈 ============
const on = (id) => $('on-' + id).checked;
const tasks = [
  { on: () => on('face') && ready.face, gap: 0, run: liveFaces },
  { on: () => (on('hand') || on('draw')) && ready.hand, gap: 0, run: detectHands },
  { on: () => (on('obj') || on('people')) && ready.obj, gap: 120, run: detectObjects },
  { on: () => on('color'), gap: 80, run: detectCol },
  { on: () => on('alpr') && alprReady && !alprBusy, gap: 150, run: sendPlateFrame },
  { on: () => $('cnnOn').checked && cnn.ready, gap: 150, run: () => cnn.predict() },
];
let fps = 0, lastT = 0, lastFps = 0;
function loop(t) {
  requestAnimationFrame(loop);
  if (!paused && !grabFrame(t)) return;
  for (const k of tasks) {
    const now = performance.now();
    if (cnn.training || !k.on() || now - (k.last || 0) < Math.max(k.gap, (k.cost || 0) * 1.6)) continue; // 慢的偵測器自動降頻，畫面不卡死
    try { k.run(now); k.err = 0; } catch (e) { if (!k.err++) console.error(e); }
    k.last = performance.now(); k.cost = k.last - now;
  }
  octx.drawImage(frame, 0, 0);
  if ($('origMask').checked && on('face')) for (const f of R.faces) mosaic(octx, f);
  processTo(pctx, frame, t);
  xctx.drawImage(proc, 0, 0);
  // 貼圖底下也一律先打馬賽克
  if (on('face') && faceMode() !== 'box') for (const f of R.faces) mosaic(xctx, f);
  drawOverlay(xctx, R.faces, true);
  if (labSeen) drawLab();
  if (on('face') && ready.face) $('out-face').textContent = R.faces.length ? `${R.faces.length} 張臉` : '沒有看到臉';
  const dt = t - lastT; lastT = t; fps += ((dt > 0 ? 1000 / dt : 0) - fps) * .08;
  if (t - lastFps > 500) { lastFps = t; $('fps').textContent = `${W}×${H}，每秒 ${Math.round(fps)} 幀`; }
}

// 開關：關閉時清掉舊結果，開啟時載入模型
const hooks = {
  face: { get: () => need('face', getFace), clear: () => { R.faces = []; } },
  hand: { get: () => need('hand', getHand), clear: () => { if (!on('draw')) R.hands = []; } },
  draw: { get: () => need('hand', getHand), clear: () => { if (!on('hand')) R.hands = []; pen = null; tip = null; } },
  obj: { get: () => need('obj', getObj), clear: () => { if (!on('people')) R.objects = []; } },
  people: { get: () => need('obj', getObj), clear: () => { if (!on('obj')) R.objects = []; } },
  color: { get() {}, clear: () => { R.colors = []; } },
  alpr: { get: startALPR, clear: () => { R.plates = []; } },
};
for (const [k, h] of Object.entries(hooks)) $('on-' + k).addEventListener('change', () => { if (on(k)) { $('out-' + k).textContent = source.kind === 'demo' ? '請先啟動攝影機' : '準備中'; h.get(); } else { h.clear(); $('out-' + k).textContent = '關閉'; } });

// ============ 存檔（一定先遮臉） ============
for (const c of [orig, out, lab]) { c.addEventListener('contextmenu', e => e.preventDefault()); c.addEventListener('dragstart', e => e.preventDefault()); }
let downloads = null, saving = false;
if (window.claude?.use) window.claude.use('downloads').then(d => { downloads = d; if (!d) $('saveNote').textContent = '這個檢視環境不提供下載。請在 claude.ai 網頁版登入後開啟本頁再存檔。'; });

const grownIn = (f, w, h) => { const b = grow(f, w, h); return { x: b.x / w, y: b.y / h, w: b.w / w, h: b.h / h }; };
// src：用來找臉的原始畫面；base：要輸出的畫面（省略時就是 src）。回傳已遮臉的新畫布
async function anonymize(src, base = src, live = []) {
  const [face, obj] = await Promise.all([getFace(), getObj()]); // 任一模型不可用就會丟出例外 → 不輸出
  ready.face = face; if (on('obj') || on('people')) ready.obj = obj;
  const w = src.width, h = src.height;
  const persons = toBoxes(obj, src).filter(o => o.cls === 'person' && o.score >= .35);
  const masks = mergeFaces([...strictFaces(face, src, persons), ...live]);
  let heads = 0;
  for (const p of persons) { // 看到人卻找不到臉（側臉、遮擋、太遠）：保守地遮住頭部
    if (masks.some(f => f.x + f.w / 2 > p.x && f.x + f.w / 2 < p.x + p.w && f.y + f.h / 2 > p.y - .03 && f.y + f.h / 2 < p.y + p.h * .6)) continue;
    const hh = Math.min(p.h * .3, p.w * w / h * .8), hw = Math.min(p.w, hh * h / w * 1.1); masks.push({ x: p.x + (p.w - hw) / 2, y: p.y, w: hw, h: hh, score: 1, head: true }); heads++;
  }
  const res = canvas(w, h), g = res.getContext('2d', { willReadFrequently: true });
  g.drawImage(base, 0, 0);
  const maskAll = (l) => l.forEach(f => mosaic(g, f));
  maskAll(masks);
  let clean = false;
  for (let i = 0; i < 4 && !clean; i++) { // 複驗成品：若遮罩以外還有臉，補遮後再查
    const left = strictFaces(face, res, persons).filter(f => !masks.some(m => iou(grownIn(m, w, h), f).cover > .5));
    if (!left.length) clean = true; else { masks.push(...left); maskAll(left); }
  }
  if (!clean) throw new Error('複驗後仍偵測到人臉，已取消');
  return { canvas: res, ctx: g, masks, faces: masks.length - heads, heads };
}
async function safePhoto(kind, withMarks) {
  const src = canvas(W, H); src.getContext('2d', { willReadFrequently: true }).drawImage(frame, 0, 0); // 先凍結這一幀
  const saved = { ...R }, live = R.faces.map(f => ({ ...f }));
  let base = src;
  if (kind !== 'orig') { base = canvas(W, H); processTo(base.getContext('2d', { willReadFrequently: true }), src); }
  const r = await anonymize(src, base, live);
  if (kind !== 'orig' && withMarks) { const now = { ...R }; Object.assign(R, saved); drawOverlay(r.ctx, r.masks.filter(m => !m.head), false); Object.assign(R, now); }
  return r;
}
async function deliver(filename, blob) {
  if (window.claude?.use) { // claude.ai 內由平台負責下載
    downloads ??= await window.claude.use('downloads');
    if (!downloads) throw new Error('這個檢視環境不提供下載');
    await downloads.save({ filename, data: blob }); return;
  }
  const a = el('a', { href: URL.createObjectURL(blob), download: filename }); a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 6e4);
}

async function save(kind) {
  if (saving) return; saving = true;
  const btns = [$('saveOut'), $('saveOrig')]; btns.forEach(b => { b.disabled = true; });
  $('saveNote').textContent = '正在檢查人臉';
  try {
    const { canvas: c, faces, heads } = await safePhoto(kind, $('marks').checked);
    const blob = await new Promise(r => c.toBlob(r, 'image/png'));
    const filename = `camera-${stamp()}-${kind === 'orig' ? 'original' : 'processed'}.png`;
    const pv = $('preview'); pv.width = 320; pv.height = Math.round(320 * H / W); pv.getContext('2d').drawImage(c, 0, 0, pv.width, pv.height); pv.hidden = false;
    const what = faces || heads ? `已遮蔽 ${faces} 張臉${heads ? `，另遮住 ${heads} 個看不到臉的頭部` : ''}` : '沒有偵測到人臉';
    try { await deliver(filename, blob); } catch (e) { $('saveNote').textContent = `${what}。下載未完成${e?.message ? '：' + e.message : ''}`; return; }
    $('saveNote').textContent = `${what}，已存成 ${filename}`;
  } catch (e) { console.error(e); $('saveNote').textContent = `沒有存檔：${e?.message || e}`; say('為保護隱私，無法完成人臉檢查時不會存檔'); }
  finally { saving = false; btns.forEach(b => { b.disabled = false; }); }
}
$('saveOut').onclick = () => save('out');
$('saveOrig').onclick = () => save('orig');

// ============ 啟動 ============
$('res').onchange = () => { orig.width = 0; };
toDemo(); requestAnimationFrame(loop);
try { const p = +sessionStorage.getItem(PENDING); sessionStorage.removeItem(PENDING); if (p && Date.now() - p < 60000) startCamera(); } catch {}
