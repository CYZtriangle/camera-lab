// 即時訓練的簡易 CNN 分類器。模型從零開始訓練，全部在瀏覽器內執行。
/* global tf */
import { zip, stamp, folderName, reportBody, reportStyle, reportHTML, historyCSV, perClass } from './report.js';

const S = 64;                       // 輸入影像邊長
const P = 320;                      // 保留的照片邊長（匯出用）
const MAX = 200;                    // 每類照片上限
const $ = (id) => document.getElementById(id);
const PALETTE = ['#d8241c', '#0a5cff', '#00854a', '#a14bd0', '#b86800'];
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };

export function createCNN({ grabROI, say, loadTF, deliver, anonymize }) {
  let uid = 0;
  const classes = [];
  let model = null, act = null, training = false, stop = false, trainedNames = [], predictions = null, hist = null, result = null, exporting = false;
  const roi = document.createElement('canvas'); roi.width = roi.height = S;
  const rctx = roi.getContext('2d', { willReadFrequently: true });
  rctx.imageSmoothingQuality = 'high';
  const photo = document.createElement('canvas'); photo.width = photo.height = P;
  const phctx = photo.getContext('2d'); phctx.imageSmoothingQuality = 'high';

  // ---------- 類別與樣本 ----------
  function addClass(name) {
    if (classes.length >= 5) return;
    const c = { id: ++uid, name: name || `類別 ${classes.length + 1}`, color: PALETTE.find(p => !classes.some(k => k.color === p)), samples: [] };
    classes.push(c);
    const thumbs = el('div', { className: 'thumbs' }), count = el('span', { className: 'count' });
    const input = el('input', { id: `cls-${c.id}`, value: c.name, maxLength: 12, ariaLabel: '類別名稱' });
    input.oninput = () => { c.name = input.value.trim() || '未命名'; };
    const hold = el('button', { type: 'button', className: 'btn hold', textContent: '按住拍攝' });
    const file = el('input', { type: 'file', className: 'vh', id: `up-${c.id}`, multiple: true, accept: 'image/*' });
    const up = el('label', { className: 'filebtn' }, '上傳照片', file);
    file.onchange = async () => { await addFiles(file.files); file.value = ''; };
    const undo = el('button', { type: 'button', className: 'btn quiet', textContent: '刪最後一張' });
    const clear = el('button', { type: 'button', className: 'btn quiet', textContent: '清空' });
    const del = el('button', { type: 'button', className: 'btn quiet', textContent: '移除類別' });
    let timer = 0;
    const start = (e) => { e.preventDefault(); if (timer || training) return; hold.classList.add('on'); shoot(); timer = setInterval(shoot, 120); };
    const end = () => { clearInterval(timer); timer = 0; hold.classList.remove('on'); };
    const shoot = () => { if (c.samples.length < MAX) { grabROI(phctx, P); c.samples.push(sample()); draw(); } else { end(); say(`每個類別最多 ${MAX} 張`); } };
    async function addFiles(list) {
      if (training || exporting) return say('訓練或匯出進行中，請稍後再上傳');
      let ok = 0, bad = 0, over = 0;
      for (const f of [...list]) {
        if (c.samples.length >= MAX) { over++; continue; }
        try {
          const b = await createImageBitmap(f), s = Math.min(b.width, b.height); // 取正中央的正方形
          phctx.drawImage(b, (b.width - s) / 2, (b.height - s) / 2, s, s, 0, 0, P, P); b.close();
          c.samples.push(sample()); ok++; if (ok % 8 === 0) draw();
        } catch { bad++; }
      }
      draw();
      say([`「${c.name}」加入 ${ok} 張照片`, bad && `${bad} 個檔案無法讀取（請用 JPG、PNG 或 WebP）`, over && `${over} 張超過每類 ${MAX} 張的上限`].filter(Boolean).join('，'));
    }
    hold.addEventListener('pointerdown', (e) => { start(e); try { hold.setPointerCapture(e.pointerId); } catch {} }); // 版面移動也不會中斷
    for (const ev of ['pointerup', 'pointercancel', 'lostpointercapture', 'blur']) hold.addEventListener(ev, end);
    hold.addEventListener('keydown', (e) => { if (e.key === ' ' || e.key === 'Enter') start(e); });
    hold.addEventListener('keyup', end);
    hold.addEventListener('contextmenu', (e) => e.preventDefault());
    undo.onclick = () => { if (!training) { c.samples.pop(); draw(); } };
    clear.onclick = () => { if (!training) { c.samples.length = 0; draw(); } };
    del.onclick = () => {
      if (training) return;
      if (classes.length <= 2) return say('分類至少需要 2 個類別');
      classes.splice(classes.indexOf(c), 1); c.row.remove(); refresh();
    };
    const draw = () => { count.textContent = `${c.samples.length} 張`; thumbs.replaceChildren(...c.samples.slice(-8).map(s => s.thumb)); refresh(); };
    c.row = el('div', { className: 'cls' },
      el('div', { className: 'cls-head' }, el('i', { className: 'dot', style: `background:${c.color}` }), input, count),
      thumbs, el('div', { className: 'row' }, hold, up, undo, clear, del));
    c.row.addEventListener('dragover', (e) => { e.preventDefault(); c.row.classList.add('drop'); });
    c.row.addEventListener('dragleave', () => c.row.classList.remove('drop'));
    c.row.addEventListener('drop', (e) => { e.preventDefault(); c.row.classList.remove('drop'); if (e.dataTransfer.files.length) addFiles(e.dataTransfer.files); });
    $('classes').append(c.row);
    draw();
  }

  function sample() { // 目前 photo 畫布上的內容 → 一張樣本
    rctx.drawImage(photo, 0, 0, S, S);
    const d = rctx.getImageData(0, 0, S, S).data, x = new Uint8Array(S * S * 3);
    for (let i = 0, j = 0; i < d.length; i += 4) { x[j++] = d[i]; x[j++] = d[i + 1]; x[j++] = d[i + 2]; }
    const thumb = el('canvas', { width: S, height: S }); thumb.getContext('2d').drawImage(roi, 0, 0);
    return { x, thumb, blob: new Promise(r => photo.toBlob(r, 'image/jpeg', .9)) }; // toBlob 會立刻擷取當下內容
  }

  function refresh() {
    exportUI();
    $('addClass').disabled = classes.length >= 5 || training;
    const min = Math.min(...classes.map(c => c.samples.length));
    $('train').disabled = training || min < 5;
    $('trainHint').textContent = training ? '訓練中，請稍候。' : min < 5
      ? '每個類別至少拍 5 張才能訓練，建議 30 張以上，並變換角度與距離。'
      : `共 ${classes.reduce((a, c) => a + c.samples.length, 0)} 張樣本，可以開始訓練。`;
  }

  // ---------- 模型 ----------
  function build(n, lr) {
    const L = tf.layers, m = tf.sequential();
    m.add(L.conv2d({ inputShape: [S, S, 3], filters: 8, kernelSize: 3, activation: 'relu', kernelInitializer: 'heNormal' }));
    m.add(L.maxPooling2d({ poolSize: 2 }));
    m.add(L.conv2d({ filters: 16, kernelSize: 3, activation: 'relu', kernelInitializer: 'heNormal' }));
    m.add(L.maxPooling2d({ poolSize: 2 }));
    m.add(L.conv2d({ filters: 32, kernelSize: 3, activation: 'relu', kernelInitializer: 'heNormal' }));
    m.add(L.maxPooling2d({ poolSize: 2 }));
    m.add(L.flatten());
    m.add(L.dropout({ rate: .3 }));
    m.add(L.dense({ units: 48, activation: 'relu', kernelInitializer: 'heNormal' }));
    m.add(L.dense({ units: n, activation: 'softmax' }));
    m.compile({ optimizer: tf.train.adam(lr), loss: 'categoricalCrossentropy', metrics: ['accuracy'] });
    return m;
  }

  const NAMES = { Conv2D: '卷積', MaxPooling2D: '最大池化', Flatten: '攤平', Dropout: '隨機丟棄', Dense: '全連接' };
  function showArch() {
    const rows = model.layers.map((l) => {
      const cfg = l.getConfig(), type = l.getClassName();
      const note = type === 'Conv2D' ? `${cfg.filters} 個 3×3，ReLU` : type === 'MaxPooling2D' ? '2×2' : type === 'Dropout' ? `${cfg.rate * 100}%`
        : type === 'Dense' ? (cfg.activation === 'softmax' ? 'Softmax' : 'ReLU') : '';
      return [NAMES[type] || type, note, l.outputShape.slice(1).join('×'), l.countParams().toLocaleString()];
    });
    const all = [['輸入', 'RGB，0~1', `${S}×${S}×3`, '0'], ...rows];
    $('arch').replaceChildren(...all.map(r => el('tr', {}, ...r.map(t => el('td', { textContent: t })))));
    $('params').textContent = model.countParams().toLocaleString();
    return all;
  }

  // 資料增強：平移、亮度、水平翻轉
  function augment(x) {
    const out = new Float32Array(x.length), dx = Math.round(Math.random() * 12 - 6), dy = Math.round(Math.random() * 12 - 6);
    const b = .75 + Math.random() * .5, flip = Math.random() < .5;
    for (let r = 0; r < S; r++) for (let c = 0; c < S; c++) {
      const sr = Math.min(S - 1, Math.max(0, r + dy)); let sc = Math.min(S - 1, Math.max(0, c + dx)); if (flip) sc = S - 1 - sc;
      for (let k = 0; k < 3; k++) out[(r * S + c) * 3 + k] = Math.min(1, x[(sr * S + sc) * 3 + k] / 255 * b);
    }
    return out;
  }
  const shuffle = (a) => { for (let i = a.length - 1; i > 0; i--) { const j = Math.random() * (i + 1) | 0; [a[i], a[j]] = [a[j], a[i]]; } return a; };

  async function train() {
    if (training) return;
    if (exporting) return say('匯出進行中，請稍後再訓練');
    training = true; stop = false; predictions = null; result = null; refresh();
    $('stopTrain').hidden = false; $('train').hidden = true;
    let xs, ys, vx, vy;
    try {
      $('trainState').textContent = '載入 TensorFlow.js';
      await loadTF();
      const epochs = +$('epochs').value, lr = +$('lr').value, batch = +$('batch').value, aug = $('augment').checked;
      const n = classes.length, tr = [], va = [];
      trainedNames = classes.map(c => ({ name: c.name, color: c.color }));
      classes.forEach((c, i) => { // 每類各自切出 20% 當驗證集，且切分在增強之前，避免洩漏
        const s = shuffle(c.samples.map(s => s.x)), v = Math.max(1, Math.round(s.length * .2));
        s.forEach((x, j) => {
          if (j < v) va.push([Float32Array.from(x, q => q / 255), i]);
          else { tr.push([Float32Array.from(x, q => q / 255), i]); if (aug) for (let k = 0; k < 3; k++) tr.push([augment(x), i]); }
        });
      });
      shuffle(tr);
      const pack = (set) => {
        const f = new Float32Array(set.length * S * S * 3); set.forEach(([x], i) => f.set(x, i * S * S * 3));
        return [tf.tensor4d(f, [set.length, S, S, 3]), tf.tidy(() => tf.oneHot(tf.tensor1d(set.map(s => s[1]), 'int32'), n).toFloat())];
      };
      [xs, ys] = pack(tr); [vx, vy] = pack(va);
      model?.dispose(); model = null; act = null;
      const m = model = build(n, lr), arch = showArch(), photos = classes.map(c => c.samples.length);
      $('nTrain').textContent = tr.length; $('nVal').textContent = va.length; $('backend').textContent = tf.getBackend().toUpperCase();
      hist = { loss: [], val_loss: [], acc: [], val_acc: [] };
      const t0 = performance.now(), steps = Math.ceil(tr.length / batch);
      $('trainState').textContent = '訓練中';
      await m.fit(xs, ys, {
        epochs, batchSize: batch, validationData: [vx, vy], shuffle: true, yieldEvery: 'batch',
        callbacks: {
          onBatchEnd: async (b) => { $('progress').value = (hist.loss.length + (b + 1) / steps) / epochs; if (stop) m.stopTraining = true; await tf.nextFrame(); },
          onEpochEnd: async (e, g) => {
            for (const k in hist) hist[k].push(g[k]);
            $('mEpoch').textContent = `${e + 1} / ${epochs}`;
            $('mLoss').textContent = g.loss.toFixed(3); $('mVLoss').textContent = g.val_loss.toFixed(3);
            $('mAcc').textContent = pct(g.acc); $('mVAcc').textContent = pct(g.val_acc);
            $('mTime').textContent = `${((performance.now() - t0) / 1000).toFixed(1)} 秒`;
            drawCharts(epochs);
            await tf.nextFrame();
          },
        },
      });
      $('progress').value = 1;
      const matrix = confusion(m, vx, va, n);
      result = { names: trainedNames.map(c => c.name), photos, confusion: matrix, hist, arch, params: m.countParams(), epochs, lr, batch, augment: aug, nTrain: tr.length, nVal: va.length,
        backend: tf.getBackend().toUpperCase(), seconds: (performance.now() - t0) / 1000, stopped: stop, date: new Date().toLocaleString('zh-TW', { hour12: false }) };
      act = tf.model({ inputs: m.inputs, outputs: [m.layers[0].output, m.outputs[0]] });
      $('trainState').textContent = stop ? `已提前停止，使用第 ${hist.loss.length} 輪的結果` : '訓練完成，正在即時辨識';
      $('cnnOn').checked = true;
    } catch (e) {
      console.error(e); $('trainState').textContent = '訓練失敗：' + (e?.message || e);
      model?.dispose(); model = null; act = null;
    } finally {
      for (const t of [xs, ys, vx, vy]) t?.dispose();
      training = false; $('stopTrain').hidden = true; $('train').hidden = false; refresh();
    }
  }
  const pct = (v) => (v * 100).toFixed(0) + '%';

  function confusion(m, vx, va, n) {
    const p = tf.tidy(() => m.predict(vx).argMax(1).dataSync()), t = Array.from({ length: n }, () => new Array(n).fill(0));
    va.forEach(([, y], i) => t[y][p[i]]++);
    const head = el('tr', {}, el('th', { textContent: '實際＼預測' }), ...trainedNames.map(c => el('th', { textContent: c.name })));
    $('confusion').replaceChildren(head, ...t.map((r, i) => {
      const sum = r.reduce((a, b) => a + b, 0) || 1;
      return el('tr', {}, el('th', { textContent: trainedNames[i].name }), ...r.map((v, j) => {
        const a = v / sum, td = el('td', { textContent: v });
        if (v) td.style.cssText = `background:color-mix(in srgb, ${i === j ? '#00854a' : '#d8241c'} ${Math.round(20 + a * 60)}%, var(--card));color:${a > .5 ? '#fff' : 'inherit'}`;
        return td;
      }));
    }));
    $('confusionBox').hidden = false;
    return t;
  }

  // ---------- 訓練曲線 ----------
  function drawCharts(epochs) {
    chart($('chLoss'), [hist.loss, hist.val_loss], epochs, Math.max(.5, ...hist.loss, ...hist.val_loss), v => v.toFixed(1));
    chart($('chAcc'), [hist.acc, hist.val_acc], epochs, 1, v => Math.round(v * 100) + '%');
  }
  function chart(svg, series, epochs, max, fmt) {
    const W = svg.clientWidth || 300, H = 170, l = 42, r = 10, t = 10, b = 26;
    const X = (i) => l + (epochs > 1 ? i / (epochs - 1) : 0) * (W - l - r), Y = (v) => t + (1 - Math.min(1, v / max)) * (H - t - b);
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    let s = '';
    for (const g of [0, .5, 1]) s += `<line x1="${l}" x2="${W - r}" y1="${Y(g * max)}" y2="${Y(g * max)}" class="grid"/><text x="${l - 6}" y="${Y(g * max) + 4}" text-anchor="end">${fmt(g * max)}</text>`;
    s += `<text x="${l}" y="${H - 6}">第 1 輪</text><text x="${W - r}" y="${H - 6}" text-anchor="end">第 ${epochs} 輪</text>`;
    series.forEach((d, i) => {
      s += `<polyline class="s${i}" points="${d.map((v, j) => X(j).toFixed(1) + ',' + Y(v).toFixed(1)).join(' ')}"/>`;
      if (d.length) s += `<circle class="s${i}" cx="${X(d.length - 1)}" cy="${Y(d.at(-1))}" r="3.5"/>`;
    });
    svg.innerHTML = s; // 只含本程式算出的數字
  }
  const ro = new ResizeObserver(() => { if (hist?.loss.length) drawCharts(+$('epochs').value); });
  ro.observe($('chLoss'));

  // ---------- 即時辨識 ----------
  let busy = false;
  async function predict() {
    if (!act || training || busy) return;
    busy = true;
    try {
      grabROI(phctx, P); rctx.drawImage(photo, 0, 0, S, S); // 與拍攝樣本走相同的縮圖流程
      const [maps, probs] = tf.tidy(() => {
        const [a, p] = act.predict(tf.browser.fromPixels(roi).toFloat().div(255).expandDims(0));
        const mx = a.max([1, 2], true).add(1e-6);
        return [a.div(mx).squeeze([0]), p.squeeze([0])];
      });
      const [m, p] = await Promise.all([maps.data(), probs.data()]);
      const [h, w, n] = maps.shape; maps.dispose(); probs.dispose();
      predictions = trainedNames.map((c, i) => ({ ...c, p: p[i] }));
      const cv = $('featmap'), g = cv.getContext('2d'); cv.width = w * n; cv.height = h;
      const img = g.createImageData(w * n, h);
      for (let k = 0; k < n; k++) for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        const o = (y * w * n + k * w + x) * 4, v = m[(y * w + x) * n + k] * 255;
        img.data[o] = img.data[o + 1] = img.data[o + 2] = v; img.data[o + 3] = 255;
      }
      g.putImageData(img, 0, 0); $('featBox').hidden = false;
      $('bars').replaceChildren(...predictions.map(q => el('div', { className: 'bar' },
        el('span', { textContent: q.name }), el('div', { className: 'track' }, el('i', { style: `width:${q.p * 100}%;background:${q.color}` })), el('b', { textContent: pct(q.p) }))));
    } finally { busy = false; }
  }

  // ---------- 匯出 ----------
  function exportUI() {
    const total = classes.reduce((a, c) => a + c.samples.length, 0), lock = training || exporting;
    for (const id of ['viewReport', 'dlReport', 'dlModel']) $(id).disabled = lock || !result;
    $('dlPhotos').disabled = lock || !total; $('dlAll').disabled = lock || !result || !total;
    $('exSummary').textContent = result
      ? `${result.names.length} 類，驗證準確率 ${pct(result.hist.val_acc.at(-1))}，目前共 ${total} 張照片。`
      : total ? `目前共 ${total} 張照片。完成訓練後可匯出報告與模型。` : '拍攝或上傳照片後即可下載，完成訓練後可匯出報告與模型。';
  }
  const note = (t) => { $('exNote').textContent = t; };
  // 每張照片都先檢查人臉並打馬賽克；檢查無法完成就整批不匯出
  async function photoFiles(prefix = '') {
    const files = [], total = classes.reduce((a, c) => a + c.samples.length, 0); let n = 0, masked = 0;
    for (const [i, c] of classes.entries()) for (const [j, s] of c.samples.entries()) {
      const b = await createImageBitmap(await s.blob); phctx.drawImage(b, 0, 0); b.close();
      const src = document.createElement('canvas'); src.width = src.height = P; src.getContext('2d', { willReadFrequently: true }).drawImage(photo, 0, 0);
      const r = await anonymize(src); if (r.faces || r.heads) masked++;
      files.push({ name: `${prefix}${folderName(i, c.name)}/${String(j + 1).padStart(3, '0')}.jpg`, data: await new Promise(q => r.canvas.toBlob(q, 'image/jpeg', .92)) });
      if (++n % 3 === 0 || n === total) { note(`正在檢查人臉並準備下載 ${n} / ${total}`); $('exProgress').value = n / total; await new Promise(q => setTimeout(q)); }
    }
    return { files, n, masked };
  }
  async function modelFiles(prefix = '') {
    let a; await model.save(tf.io.withSaveHandler(async (x) => { a = x; return { modelArtifactsInfo: { dateSaved: new Date(), modelTopologyType: 'JSON' } }; }));
    const json = { format: 'layers-model', generatedBy: a.generatedBy, convertedBy: null, modelTopology: a.modelTopology, weightsManifest: [{ paths: ['weights.bin'], weights: a.weightSpecs }] };
    return [
      { name: prefix + 'model.json', data: JSON.stringify(json) },
      { name: prefix + 'weights.bin', data: tf.io.CompositeArrayBuffer ? tf.io.CompositeArrayBuffer.join(a.weightData) : a.weightData },
      { name: prefix + 'labels.json', data: JSON.stringify({ labels: result.names, input: [S, S, 3], range: '0~1, RGB' }, null, 2) },
    ];
  }
  const infoFiles = () => [
    { name: 'report.html', data: reportHTML(result) }, { name: 'history.csv', data: historyCSV(result) },
    { name: 'result.json', data: JSON.stringify({ ...result, perClass: perClass(result) }, null, 2) },
  ];
  async function run(job) {
    if (exporting || training) return;
    exporting = true; exportUI(); $('exProgress').hidden = false; $('exProgress').value = 0;
    try { note(await job()); }
    catch (e) { console.error(e); note(e?.code === 'declined' ? '已取消下載。' : `沒有匯出：${e?.message || e}`); }
    finally { exporting = false; $('exProgress').hidden = true; exportUI(); }
  }
  const maskNote = (p) => p.masked ? `其中 ${p.masked} 張有人，已遮臉` : '沒有偵測到人臉';
  $('dlReport').onclick = () => run(async () => { const f = `cnn-report-${stamp()}.html`; await deliver(f, new Blob([reportHTML(result)], { type: 'text/html' })); return `已匯出 ${f}，可用瀏覽器開啟或列印成 PDF。`; });
  $('dlPhotos').onclick = () => run(async () => { note('正在準備人臉檢查'); const p = await photoFiles(), f = `cnn-photos-${stamp()}.zip`; await deliver(f, await zip(p.files)); return `已下載 ${p.n} 張照片，${maskNote(p)}。`; });
  $('dlModel').onclick = () => run(async () => { const f = `cnn-model-${stamp()}.zip`; await deliver(f, await zip(await modelFiles())); return `已匯出 ${f}（TensorFlow.js 格式）。`; });
  $('dlAll').onclick = () => run(async () => {
    note('正在準備人臉檢查'); const p = await photoFiles('photos/'), f = `cnn-all-${stamp()}.zip`;
    await deliver(f, await zip([...infoFiles(), ...await modelFiles('model/'), ...p.files])); return `已下載報告、模型與 ${p.n} 張照片，${maskNote(p)}。`;
  });
  const dlg = $('reportDlg'), host = $('reportHost').attachShadow({ mode: 'open' });
  $('viewReport').onclick = () => { host.innerHTML = `<style>${reportStyle}</style>${reportBody(result)}`; dlg.showModal(); dlg.scrollTop = 0; }; // 類別名稱已跳脫
  $('closeReport').onclick = () => dlg.close();
  $('dlReport2').onclick = () => { dlg.close(); $('dlReport').click(); };

  $('addClass').onclick = () => addClass();
  $('train').onclick = train;
  $('stopTrain').onclick = () => { stop = true; $('trainState').textContent = '正在停止'; };
  addClass('物品 A'); addClass('物品 B'); addClass('背景');
  return { predict, get ready() { return !!act && !training; }, get training() { return training; }, get top() { return predictions && [...predictions].sort((a, b) => b.p - a.p)[0]; } };
}
