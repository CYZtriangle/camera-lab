// 訓練成果的匯出：HTML 報告、CSV 紀錄、ZIP 下載。不依賴外部套件。
const esc = (s) => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
const pct = (v) => (v * 100).toFixed(1) + '%';
const safe = (s) => String(s).replace(/[^\p{L}\p{N}_-]+/gu, '_').slice(0, 40) || 'class';

export const stamp = (d = new Date()) => { const z = (n) => String(n).padStart(2, '0'); return `${d.getFullYear()}${z(d.getMonth() + 1)}${z(d.getDate())}-${z(d.getHours())}${z(d.getMinutes())}${z(d.getSeconds())}`; };
export const folderName = (i, name) => `${String(i + 1).padStart(2, '0')}_${safe(name)}`;

const CSS = `.rp{color:#141413;background:#fff;font:16px/1.6 "Hanken Grotesk","Noto Sans TC","PingFang TC","Microsoft JhengHei",sans-serif;max-width:920px;margin:auto;padding:28px 24px}
.rp *{box-sizing:border-box}.rp h1{font-size:32px;font-weight:600;line-height:1.2;margin:0 0 4px}.rp h2{font-size:21px;font-weight:600;margin:32px 0 10px;break-after:avoid}.rp p{margin:0 0 8px}.rp .m{color:#5b5b57;font-size:14px}
.rp .k{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:12px;background:#d8d8d4;padding:18px;margin-top:18px}.rp .k b{display:block;font-size:28px;line-height:1.2}.rp .k span{font-size:14px}
.rp table{border-collapse:collapse;width:100%;font-size:14px}.rp th,.rp td{border-bottom:1px solid #c4c4bf;padding:6px 8px;text-align:left}.rp .n{text-align:right;font-variant-numeric:tabular-nums}.rp .s{overflow-x:auto}
.rp .c{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:20px}.rp svg{width:100%;height:auto;font-size:13px;fill:#5b5b57}.rp tr,.rp svg{break-inside:avoid}`;

function chart(series, max, fmt) {
  const W = 420, H = 200, l = 44, r = 10, t = 10, b = 26, n = series[0].length;
  const X = (i) => l + (n > 1 ? i / (n - 1) : 0) * (W - l - r), Y = (v) => t + (1 - Math.min(1, v / max)) * (H - t - b);
  const line = (d, c) => `<polyline fill="none" stroke="${c}" stroke-width="2.5" points="${d.map((v, i) => X(i).toFixed(1) + ',' + Y(v).toFixed(1)).join(' ')}"/><circle cx="${X(n - 1)}" cy="${Y(d[n - 1])}" r="3.5" fill="${c}"/>`;
  return `<svg viewBox="0 0 ${W} ${H}" role="img">${[0, .5, 1].map(g => `<line x1="${l}" x2="${W - r}" y1="${Y(g * max)}" y2="${Y(g * max)}" stroke="#c4c4bf"/><text x="${l - 6}" y="${Y(g * max) + 4}" text-anchor="end">${fmt(g * max)}</text>`).join('')}<text x="${l}" y="${H - 6}">第 1 輪</text><text x="${W - r}" y="${H - 6}" text-anchor="end">第 ${n} 輪</text>${line(series[0], '#141413')}${line(series[1], '#0a5cff')}</svg>`;
}

export function perClass(r) {
  return r.names.map((name, i) => {
    const row = r.confusion[i].reduce((a, b) => a + b, 0), col = r.confusion.reduce((a, q) => a + q[i], 0), ok = r.confusion[i][i];
    return { name, photos: r.photos[i], val: row, recall: row ? ok / row : null, precision: col ? ok / col : null };
  });
}

export function reportBody(r) {
  const last = (k) => r.hist[k].at(-1), td = (v, n) => `<td${n ? ' class="n"' : ''}>${esc(v)}</td>`, q = (v) => v == null ? '無資料' : pct(v);
  const table = (head, rows, num) => `<div class="s"><table><tr>${head.map((h, i) => `<th${num.includes(i) ? ' class="n"' : ''}>${esc(h)}</th>`).join('')}</tr>${rows.map(x => `<tr>${x.map((v, i) => td(v, num.includes(i))).join('')}</tr>`).join('')}</table></div>`;
  const conf = `<div class="s"><table><tr><th>實際＼預測</th>${r.names.map(n => `<th>${esc(n)}</th>`).join('')}</tr>${r.confusion.map((row, i) => { const s = row.reduce((a, b) => a + b, 0) || 1; return `<tr><th>${esc(r.names[i])}</th>${row.map((v, j) => `<td style="${v ? `background:rgba(${i === j ? '0,133,74' : '216,36,28'},${(.15 + v / s * .35).toFixed(2)})` : ''}">${v}</td>`).join('')}</tr>`; }).join('')}</table></div>`;
  return `<div class="rp"><h1>CNN 訓練成果報告</h1><p class="m">${esc(r.date)}，由無人機即時影像實驗室產生</p>
<div class="k"><div><b>${pct(last('val_acc'))}</b><span>驗證準確率</span></div><div><b>${last('val_loss').toFixed(3)}</b><span>驗證損失</span></div><div><b>${r.names.length}</b><span>類別</span></div><div><b>${r.photos.reduce((a, b) => a + b, 0)}</b><span>照片</span></div><div><b>${r.seconds.toFixed(1)} 秒</b><span>訓練耗時</span></div></div>
<h2>各類別表現</h2>${table(['類別', '照片', '驗證張數', '召回率', '精確率'], perClass(r).map(c => [c.name, c.photos, c.val, q(c.recall), q(c.precision)]), [1, 2, 3, 4])}
<p class="m">召回率：該類照片有多少被認對。精確率：被判為該類的結果有多少是對的。驗證張數少時，數字僅供參考。</p>
<h2>訓練曲線</h2><p class="m"><b style="color:#141413">黑線</b>為訓練集，<b style="color:#0a5cff">藍線</b>為驗證集。</p><div class="c"><div><b>損失（交叉熵）</b>${chart([r.hist.loss, r.hist.val_loss], Math.max(.5, ...r.hist.loss, ...r.hist.val_loss), v => v.toFixed(1))}</div><div><b>準確率</b>${chart([r.hist.acc, r.hist.val_acc], 1, v => Math.round(v * 100) + '%')}</div></div>
<h2>驗證集混淆矩陣</h2>${conf}
<h2>訓練設定</h2>${table(['項目', '值'], [['完成輪數', `${r.hist.loss.length} / ${r.epochs}${r.stopped ? '（提前停止）' : ''}`], ['學習率', r.lr], ['批次大小', r.batch], ['資料增強', r.augment ? '開啟（平移、亮度、翻轉）' : '關閉'], ['訓練張數（含增強）', r.nTrain], ['驗證張數', r.nVal], ['優化器', 'Adam'], ['損失函數', '分類交叉熵'], ['運算後端', r.backend]], [])}
<h2>網路架構</h2>${table(['層', '設定', '輸出', '參數'], r.arch, [3])}<p class="m">可訓練參數共 ${r.params.toLocaleString()} 個。</p>
<h2>每輪紀錄</h2>${table(['輪', '訓練損失', '驗證損失', '訓練準確率', '驗證準確率'], r.hist.loss.map((v, i) => [i + 1, v.toFixed(4), r.hist.val_loss[i].toFixed(4), pct(r.hist.acc[i]), pct(r.hist.val_acc[i])]), [0, 1, 2, 3, 4])}</div>`;
}
export const reportStyle = CSS;
export const reportHTML = (r) => `<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CNN 訓練成果報告</title><style>body{margin:0}${CSS}</style></head><body>${reportBody(r)}</body></html>`;
export const historyCSV = (r) => '\uFEFF' + ['epoch,train_loss,val_loss,train_accuracy,val_accuracy', ...r.hist.loss.map((v, i) => [i + 1, v, r.hist.val_loss[i], r.hist.acc[i], r.hist.val_acc[i]].join(','))].join('\r\n');

// ---------- ZIP（不壓縮；JPEG 與權重本來就壓不太動） ----------
const TABLE = Uint32Array.from({ length: 256 }, (_, n) => { for (let k = 0; k < 8; k++) n = n & 1 ? 0xEDB88320 ^ (n >>> 1) : n >>> 1; return n >>> 0; });
function crc32(u) { let c = ~0; for (let i = 0; i < u.length; i++) c = TABLE[(c ^ u[i]) & 255] ^ (c >>> 8); return ~c >>> 0; }
export async function zip(files) { // [{ name, data: string | Blob | Uint8Array | ArrayBuffer }]
  const enc = new TextEncoder(), parts = [], central = [], d = new Date();
  const time = d.getHours() << 11 | d.getMinutes() << 5 | d.getSeconds() >> 1, date = (d.getFullYear() - 1980) << 9 | (d.getMonth() + 1) << 5 | d.getDate();
  let offset = 0;
  for (const f of files) {
    const name = enc.encode(f.name), u = typeof f.data === 'string' ? enc.encode(f.data) : f.data instanceof Blob ? new Uint8Array(await f.data.arrayBuffer()) : new Uint8Array(f.data);
    const crc = crc32(u);
    const head = (sig, extra) => { // 本地檔頭與中央目錄共用的欄位
      const v = new DataView(new ArrayBuffer(extra ? 46 : 30)); let p = 0;
      const w2 = (x) => { v.setUint16(p, x, true); p += 2; }, w4 = (x) => { v.setUint32(p, x, true); p += 4; };
      w4(sig); if (extra) w2(20); w2(20); w2(0x0800); w2(0); w2(time); w2(date); w4(crc); w4(u.length); w4(u.length); w2(name.length); w2(0);
      if (extra) { w2(0); w2(0); w2(0); w4(0); w4(offset); }
      return new Uint8Array(v.buffer);
    };
    central.push(head(0x02014b50, true), name);
    parts.push(head(0x04034b50, false), name, u); offset += 30 + name.length + u.length;
  }
  const size = central.reduce((a, b) => a + b.length, 0), e = new DataView(new ArrayBuffer(22));
  e.setUint32(0, 0x06054b50, true); e.setUint16(8, files.length, true); e.setUint16(10, files.length, true); e.setUint32(12, size, true); e.setUint32(16, offset, true);
  return new Blob([...parts, ...central, new Uint8Array(e.buffer)], { type: 'application/zip' });
}
