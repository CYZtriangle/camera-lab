# 無人機即時影像實驗室

在瀏覽器裡執行的攝影機影像工具，影像不會上傳。

**線上使用：https://cyztriangle.github.io/camera-lab/** （需先開啟 GitHub Pages，見下方）

建議使用桌面版 Chrome 或 Edge。第一次開啟各功能時會下載模型。

## 功能

- 影像處理：灰階、RGB 通道、直方圖均衡化、可自訂的 3×3 與 5×5 卷積
- 人臉馬賽克或貼圖
- 車牌辨識、人數統計、80 類物件偵測、多色偵測
- 剪刀、石頭、布與手掌骨架，食指空中畫圖
- 現場訓練 CNN 分類器：拍攝或上傳照片，最多 5 類，匯出報告、模型與照片

存檔與下載照片前，都會偵測人臉並打上馬賽克；檢查無法完成就不輸出。偵測不保證百分之百，公開照片前請再看一次。

## 開啟 GitHub Pages

1. Settings → General → Danger Zone → Change repository visibility → Public（免費帳號的 Pages 需要公開儲存庫）
2. Settings → Pages → Source 選 Deploy from a branch，Branch 選 `main` 與 `/ (root)` → Save

約幾分鐘後即可使用上方網址。

## 在自己的電腦執行

需要 Python 3，執行 `python serve.py` 後開啟 http://localhost:8000 。不能直接雙擊 `index.html`。

## 檔案

| 檔案 | 內容 |
|---|---|
| `js/app.js` | 攝影機、各偵測器、標註、遮臉存檔 |
| `js/image-ops.js` | 灰階、均衡化、卷積、顏色偵測 |
| `js/cnn.js` | CNN 取樣、上傳、訓練、即時辨識、匯出 |
| `js/report.js` | 報告、CSV、ZIP |
| `js/alpr-worker.js` | 車牌偵測與辨識 |

匯出的模型是 TensorFlow.js 格式，可用 `tf.loadLayersModel('model.json')` 載入；輸入為 64×64 RGB，數值 0~1，類別順序見 `labels.json`。

## 第三方元件

| 元件 | 授權 |
|---|---|
| [MediaPipe Tasks Vision](https://github.com/google-ai-edge/mediapipe) 與其人臉、手部、EfficientDet 模型 | Apache-2.0 |
| [TensorFlow.js](https://github.com/tensorflow/tfjs) | Apache-2.0 |
| [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) | MIT |
| [open-image-models](https://github.com/ankandrew/open-image-models)、[fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) 車牌模型 | MIT |

`lib/vision_bundle.mjs` 已修改：停用使用統計回傳。
