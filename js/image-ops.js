// 影像處理：灰階、色彩通道、直方圖均衡化、卷積。全部直接處理 ImageData。

export const KERNELS = {
  none:    { name: '不使用', size: 3, k: [0,0,0, 0,1,0, 0,0,0] },
  mean:    { name: '平均模糊', size: 3, k: [1,1,1, 1,1,1, 1,1,1], div: 9 },
  gauss:   { name: '高斯模糊', size: 5, k: [1,4,6,4,1, 4,16,24,16,4, 6,24,36,24,6, 4,16,24,16,4, 1,4,6,4,1], div: 256 },
  sharpen: { name: '銳化', size: 3, k: [0,-1,0, -1,5,-1, 0,-1,0] },
  sobelx:  { name: 'Sobel 水平', size: 3, k: [-1,0,1, -2,0,2, -1,0,1], abs: true },
  sobely:  { name: 'Sobel 垂直', size: 3, k: [-1,-2,-1, 0,0,0, 1,2,1], abs: true },
  sobel:   { name: 'Sobel 邊緣強度', size: 3, k: [-1,0,1, -2,0,2, -1,0,1], magnitude: true },
  laplace: { name: 'Laplacian', size: 3, k: [0,1,0, 1,-4,1, 0,1,0], abs: true },
  emboss:  { name: '浮雕', size: 3, k: [-2,-1,0, -1,1,1, 0,1,2] },
  custom:  { name: '自訂', size: 3, k: [0,0,0, 0,1,0, 0,0,0] },
};

const luma = (r, g, b) => (r * 77 + g * 150 + b * 29) >> 8;

export function applyColorMode(d, mode) {
  if (mode === 'rgb') return;
  const ch = { r: 0, g: 1, b: 2 }[mode];
  for (let i = 0; i < d.length; i += 4) {
    if (mode === 'gray') {
      d[i] = d[i + 1] = d[i + 2] = luma(d[i], d[i + 1], d[i + 2]);
    } else {
      for (let c = 0; c < 3; c++) if (c !== ch) d[i + c] = 0;
    }
  }
}

export function histogram(d, step = 4) {
  const h = new Float32Array(256);
  for (let i = 0; i < d.length; i += 4 * step) h[luma(d[i], d[i + 1], d[i + 2])]++;
  return h;
}

// 均衡化亮度：灰階影像等同一般的直方圖均衡化，彩色影像則保留色相。
export function equalize(d) {
  const h = histogram(d, 1), n = d.length / 4, map = new Float32Array(256);
  let cum = 0, first = 0;
  for (let v = 0; v < 256; v++) if (h[v]) { first = h[v]; break; }
  for (let v = 0; v < 256; v++) {
    cum += h[v];
    map[v] = Math.max(0, (cum - first) / Math.max(1, n - first)) * 255;
  }
  for (let i = 0; i < d.length; i += 4) {
    const y = luma(d[i], d[i + 1], d[i + 2]), diff = map[y] - y;
    d[i] += diff; d[i + 1] += diff; d[i + 2] += diff; // Uint8ClampedArray 會自動截斷
  }
}

let copy = null;
export function convolve(d, w, h, kernel) {
  const { size, k, div = 1, bias = 0, abs, magnitude } = kernel;
  const r = size >> 1, taps = [];
  k.forEach((v, i) => { if (v) taps.push([((i / size | 0) - r) * w * 4 + (i % size - r) * 4, v / div, 0]); });
  let tapsY = null;
  if (magnitude) {
    tapsY = [];
    for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
      const v = k[x * size + y];
      if (v) tapsY.push([(y - r) * w * 4 + (x - r) * 4, v / div]);
    }
  }
  if (!copy || copy.length !== d.length) copy = new Uint8ClampedArray(d.length);
  copy.set(d);
  const run = (t) => ({ o: Int32Array.from(t, a => a[0]), v: Float32Array.from(t, a => a[1]) });
  const A = run(taps), B = tapsY && run(tapsY), n = A.o.length;
  const gray = isGray(copy);
  for (let y = r; y < h - r; y++) for (let x = r; x < w - r; x++) {
    const i = (y * w + x) * 4;
    for (let c = 0; c < (gray ? 1 : 3); c++) {
      let s = 0;
      for (let t = 0; t < n; t++) s += copy[i + c + A.o[t]] * A.v[t];
      if (B) {
        let q = 0;
        for (let t = 0; t < B.o.length; t++) q += copy[i + c + B.o[t]] * B.v[t];
        s = Math.sqrt(s * s + q * q);
      } else if (abs && s < 0) s = -s;
      d[i + c] = s + bias;
    }
    if (gray) d[i + 1] = d[i + 2] = d[i];
  }
  // 邊界沒有完整鄰域，填黑以免與內部混淆（模糊、銳化類保留原值）
  if (abs || magnitude) {
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      if (y >= r && y < h - r && x >= r && x < w - r) { x = w - r - 1; continue; }
      const i = (y * w + x) * 4; d[i] = d[i + 1] = d[i + 2] = 0;
    }
  }
}

function isGray(d) {
  for (let i = 0; i < d.length; i += 4 * 97) if (d[i] !== d[i + 1] || d[i] !== d[i + 2]) return false;
  return true;
}

// ---------- 顏色偵測 ----------
export function rgb2hsv(r, g, b) {
  const mx = Math.max(r, g, b), mn = Math.min(r, g, b), c = mx - mn;
  let h = 0;
  if (c) h = mx === r ? ((g - b) / c + 6) % 6 : mx === g ? (b - r) / c + 2 : (r - g) / c + 4;
  return [h * 60, mx ? c / mx : 0, mx / 255];
}

export const COLORS = {
  red:    { name: '紅', css: '#e0211b', h: [345, 12], s: .5, v: .25 },
  orange: { name: '橙', css: '#f07800', h: [13, 38], s: .6, v: .45 },
  yellow: { name: '黃', css: '#f2cc00', h: [39, 68], s: .45, v: .4 },
  green:  { name: '綠', css: '#0a9a3c', h: [75, 165], s: .35, v: .18 },
  cyan:   { name: '青', css: '#00a8b5', h: [166, 196], s: .4, v: .25 },
  blue:   { name: '藍', css: '#1450d8', h: [197, 252], s: .45, v: .2 },
  purple: { name: '紫', css: '#7a35c4', h: [253, 295], s: .3, v: .2 },
  pink:   { name: '粉紅', css: '#f0569f', h: [296, 344], s: .25, v: .45 },
  white:  { name: '白', css: '#ffffff', sMax: .12, v: .82 },
  black:  { name: '黑', css: '#111111', vMax: .16 },
};

function matcher(c, tol) {
  if (c.hsv) { // 從畫面點選的自訂顏色
    const [h, s, v] = c.hsv;
    if (s < .15 || v < .12) return (H, S, V) => Math.abs(S - s) < .15 && Math.abs(V - v) < .06 + tol / 200;
    return (H, S, V) => {
      const dh = Math.abs(H - h);
      return Math.min(dh, 360 - dh) < tol && Math.abs(S - s) < .35 && Math.abs(V - v) < .4 && S > .15;
    };
  }
  if (c.vMax) return (H, S, V) => V < c.vMax;
  if (c.sMax) return (H, S, V) => S < c.sMax && V > c.v;
  const [a, b] = c.h;
  return (H, S, V) => S >= c.s && V >= c.v && (a <= b ? H >= a && H <= b : H >= a || H <= b);
}

// 在縮小的影像上找出每個顏色的連通區塊，回傳 0~1 的正規化方框
export function detectColors(img, colors, { minArea = .003, tol = 18, max = 8 } = {}) {
  const { data: d, width: w, height: h } = img, n = w * h;
  const H = new Float32Array(n), S = new Float32Array(n), V = new Float32Array(n);
  for (let i = 0; i < n; i++) [H[i], S[i], V[i]] = rgb2hsv(d[i * 4], d[i * 4 + 1], d[i * 4 + 2]);
  const out = [], stack = new Int32Array(n);
  for (const color of colors) {
    const m = matcher(color, tol), mask = new Uint8Array(n), found = [];
    for (let i = 0; i < n; i++) mask[i] = m(H[i], S[i], V[i]) ? 1 : 0;
    for (let i = 0; i < n; i++) {
      if (!mask[i]) continue;
      let sp = 0, area = 0, x0 = w, y0 = h, x1 = 0, y1 = 0;
      stack[sp++] = i; mask[i] = 0;
      while (sp) {
        const p = stack[--sp], x = p % w, y = (p / w) | 0;
        area++;
        if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
        for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) { // 半徑 2：跨過小雜訊縫隙
          const X = x + dx, Y = y + dy;
          if (X < 0 || Y < 0 || X >= w || Y >= h) continue;
          const q = Y * w + X;
          if (mask[q]) { mask[q] = 0; stack[sp++] = q; }
        }
      }
      if (area >= minArea * n) found.push({ color, area: area / n, x: x0 / w, y: y0 / h, w: (x1 - x0 + 1) / w, h: (y1 - y0 + 1) / h });
    }
    out.push(...found.sort((a, b) => b.area - a.area).slice(0, max));
  }
  return out;
}
