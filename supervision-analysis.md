# Roboflow Supervision 深度解析

> 倉庫地址：https://github.com/roboflow/supervision
> 一句話概述：**模型無關的電腦視覺工具包**——負責偵測結果的後處理、視覺化、追蹤、計數、資料集管理與模型評估。

---

## 目錄

1. [架構總覽](#1-架構總覽)
2. [核心資料結構：Detections](#2-核心資料結構detections)
3. [模組深度解析](#3-模組深度解析)
4. [支援的 AI 模型連接器](#4-支援的-ai-模型連接器)
5. [使用教學：從入門到進階](#5-使用教學從入門到進階)
6. [運用 AI 拓展 Supervision](#6-運用-ai-拓展-supervision)
7. [實戰應用場景](#7-實戰應用場景)

---

## 1. 架構總覽

```
supervision/
├── annotators/          # 25+ 種標註器（框、遮罩、熱力圖、模糊...）
├── classification/      # 分類結果容器 (Classifications)
├── dataset/             # 資料集讀寫 (COCO / YOLO / Pascal VOC)
├── detection/
│   ├── core.py          # ★ Detections 類別——全庫核心
│   ├── line_zone.py     # 線段越界計數
│   ├── vlm.py           # 視覺語言模型解析器
│   └── tools/           # PolygonZone、InferenceSlicer、CSVSink、JSONSink、Smoother
├── draw/                # 底層繪圖原語 (draw_polygon, draw_text, Color...)
├── geometry/            # Point, Rect, Position
├── key_points/          # 人體姿態關鍵點標註
├── metrics/             # mAP, mAR, F1, Precision, Recall, ConfusionMatrix
├── tracker/             # ByteTrack 追蹤器
└── utils/               # 影片處理、圖片工具、notebook 顯示
```

### 設計哲學

| 原則 | 說明 |
|------|------|
| **模型無關** | 不綁定任何推論框架，透過 `from_*()` 類方法統一轉換 |
| **NumPy 為中心** | `Detections` 內部全部是 NumPy 陣列，支援向量化操作 |
| **可組合** | 每個 Annotator、Zone、Tracker 都是獨立元件，自由串接 |
| **NumPy 風格索引** | `detections[detections.confidence > 0.5]` 直接過濾 |

---

## 2. 核心資料結構：Detections

`sv.Detections` 是整個函式庫的心臟，統一封裝所有偵測結果：

```python
class Detections:
    xyxy: np.ndarray            # shape (N, 4) — 邊界框 [x1, y1, x2, y2]
    mask: Optional[np.ndarray]  # shape (N, H, W) — 實例分割遮罩
    confidence: Optional[np.ndarray]  # shape (N,) — 信心分數
    class_id: Optional[np.ndarray]    # shape (N,) — 類別 ID
    tracker_id: Optional[np.ndarray]  # shape (N,) — 追蹤器分配的 ID
    data: Dict[str, Any]              # 自由擴充欄位 (class_name 等)
```

### 關鍵方法

| 方法 | 用途 |
|------|------|
| `from_ultralytics()` | 從 YOLO 結果轉換 |
| `from_transformers()` | 從 HuggingFace 模型轉換 |
| `from_sam()` / `from_sam3()` | 從 SAM 分割結果轉換 |
| `from_inference()` | 從 Roboflow Inference 轉換 |
| `from_detectron2()` | 從 Detectron2 轉換 |
| `from_vlm()` | 從視覺語言模型文字輸出解析 |
| `merge()` | 合併多個 Detections |
| `__getitem__()` | NumPy 布林索引過濾 |
| `with_nms()` | 非最大值抑制 |
| `with_nmm()` | 非最大值合併 |

### 過濾操作（類似 pandas）

```python
# 只留 class_id == 0 (例如「人」)
people = detections[detections.class_id == 0]

# 只留信心 > 0.7
high_conf = detections[detections.confidence > 0.7]

# 組合條件
filtered = detections[(detections.class_id == 0) & (detections.confidence > 0.5)]
```

---

## 3. 模組深度解析

### 3.1 標註器 (Annotators)

共 25+ 種，全部實現 `annotate(scene, detections)` 介面：

| 標註器 | 效果 |
|--------|------|
| `BoxAnnotator` | 標準矩形框 |
| `BoxCornerAnnotator` | 只畫框的四個角 |
| `RoundBoxAnnotator` | 圓角矩形框 |
| `MaskAnnotator` | 半透明分割遮罩覆蓋 |
| `PolygonAnnotator` | 多邊形輪廓 |
| `HaloAnnotator` | 光暈效果遮罩 |
| `HeatMapAnnotator` | 熱力圖疊加 |
| `LabelAnnotator` | 文字標籤 |
| `RichLabelAnnotator` | 含背景色的豐富標籤 |
| `BlurAnnotator` | 偵測區域模糊（隱私保護） |
| `PixelateAnnotator` | 馬賽克效果 |
| `TraceAnnotator` | 追蹤軌跡線 |
| `CircleAnnotator` | 中心圓點 |
| `DotAnnotator` | 小圓點 |
| `EllipseAnnotator` | 底部橢圓（足球風格） |
| `TriangleAnnotator` | 底部三角標記 |
| `CropAnnotator` | 裁切並排列偵測物 |
| `PercentageBarAnnotator` | 信心百分比條 |
| `OrientedBoxAnnotator` | 旋轉邊界框 (OBB) |
| `IconAnnotator` | 自定義圖標覆蓋 |
| `BackgroundOverlayAnnotator` | 背景遮罩/變暗 |
| `ComparisonAnnotator` | 兩組偵測結果對比 |
| `ColorAnnotator` | 物件區域填色 |

### 3.2 追蹤器 (Tracker)

- **ByteTrack**：基於 ByteTrack 論文的多目標追蹤器
  - 高低信心分數的兩階段關聯
  - Kalman Filter 運動預測
  - IoU 匹配 + 匈牙利演算法

```python
tracker = sv.ByteTrack()
detections = tracker.update_with_detections(detections)
# detections.tracker_id 現在有追蹤 ID
```

### 3.3 區域工具 (Zone Tools)

| 工具 | 用途 |
|------|------|
| `PolygonZone` | 定義多邊形區域，觸發計數 |
| `LineZone` | 定義線段，計算越線次數（雙向） |
| `InferenceSlicer` | 切片推論——將大圖切成小塊分別偵測（解決小物體問題） |
| `DetectionsSmoother` | 跨幀平滑偵測結果，減少閃爍 |

### 3.4 資料匯出

| 工具 | 說明 |
|------|------|
| `CSVSink` | 將偵測結果即時寫入 CSV |
| `JSONSink` | 將偵測結果即時寫入 JSON |

### 3.5 資料集操作

```python
# 讀取 COCO 格式
ds = sv.DetectionDataset.from_coco(images_dir, annotations_path)

# 轉換為 YOLO 格式
ds.as_yolo(images_dir, annotations_dir, data_yaml_path)

# 訓練/驗證拆分
train_ds, val_ds = ds.split(split_ratio=0.8, random_state=42)

# 合併資料集
merged = sv.DetectionDataset.merge([ds1, ds2])
```

### 3.6 評估指標

```python
# 計算 mAP
map_metric = sv.MeanAveragePrecision()
map_metric.update(predictions, targets)
result = map_metric.compute()  # mAP@50, mAP@50:95
```

### 3.7 影片處理

```python
# 方法 A：回呼函式（最簡單）
sv.process_video(source_path="in.mp4", target_path="out.mp4", callback=process_frame)

# 方法 B：幀生成器 + VideoSink（最靈活）
video_info = sv.VideoInfo.from_video_path("in.mp4")
frames = sv.get_video_frames_generator("in.mp4")
with sv.VideoSink("out.mp4", video_info) as sink:
    for frame in frames:
        result = process(frame)
        sink.write_frame(result)
```

---

## 4. 支援的 AI 模型連接器

### 4.1 物件偵測 / 分割

| 框架 | 轉換方法 | 說明 |
|------|----------|------|
| **Ultralytics YOLO** (v5/v8/v11) | `from_ultralytics()` | 最常用，支援偵測+分割+OBB |
| **Roboflow Inference** | `from_inference()` | Roboflow 雲端/本地推論 |
| **RF-DETR** | 直接返回 `sv.Detections` | 無需轉換 |
| **HuggingFace Transformers** | `from_transformers()` | DETR、Mask R-CNN 等 |
| **Detectron2** | `from_detectron2()` | Facebook 偵測框架 |
| **MMDetection** | `from_mmdetection()` | OpenMMLab 生態系 |
| **SAM / SAM3** | `from_sam()` / `from_sam3()` | Meta 分割一切模型 |
| **YOLO-NAS** | `from_yolo_nas()` | Deci AI 架構搜尋模型 |
| **TensorFlow** | `from_tensorflow()` | TF Object Detection API |
| **PaddleDetection** | `from_paddledet()` | 百度飛槳 |
| **DeepSparse** | `from_deepsparse()` | Neural Magic 優化推論 |
| **NCNN** | `from_ncnn()` | 騰訊行動端推論 |
| **Azure CV** | `from_azure_analyze_image()` | 微軟 Azure |
| **EasyOCR** | `from_easyocr()` | OCR 文字偵測 |

### 4.2 視覺語言模型 (VLM)

透過 `sv.Detections.from_vlm()` 解析 VLM 的文字輸出為結構化偵測：

| 模型 | 支援 |
|------|------|
| **Google PaliGemma** | 邊界框解析 |
| **Microsoft Florence-2** | OD、密集標註、OCR、開放詞彙偵測 |
| **Alibaba Qwen 2.5-VL / 3-VL** | 視覺問答 + 定位 |
| **DeepSeek VL 2** | 多模態理解 + 定位 |
| **Google Gemini 2.0 / 2.5** | 多模態定位 |
| **Moondream** | 輕量級 VLM 定位 |

### 4.3 分類

| 框架 | 轉換方法 |
|------|----------|
| **OpenAI CLIP** | `Classifications.from_clip()` |

---

## 5. 使用教學：從入門到進階

### 5.0 安裝

```bash
pip install supervision
# 完整安裝（含範例素材）
pip install "supervision[assets]"
```

### 5.1 基礎：偵測 + 標註

```python
import cv2
import supervision as sv
from ultralytics import YOLO

# 1. 載入模型與圖片
model = YOLO("yolov8n.pt")
image = cv2.imread("street.jpg")

# 2. 推論
results = model(image)[0]
detections = sv.Detections.from_ultralytics(results)

# 3. 標註
box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()

annotated = box_annotator.annotate(scene=image.copy(), detections=detections)
annotated = label_annotator.annotate(scene=annotated, detections=detections)

cv2.imwrite("output.jpg", annotated)
```

### 5.2 影片追蹤

```python
import supervision as sv
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
tracker = sv.ByteTrack()
box_annotator = sv.BoxAnnotator()
trace_annotator = sv.TraceAnnotator()

def callback(frame, index):
    results = model(frame)[0]
    detections = sv.Detections.from_ultralytics(results)
    detections = tracker.update_with_detections(detections)

    annotated = box_annotator.annotate(frame.copy(), detections)
    annotated = trace_annotator.annotate(annotated, detections)
    return annotated

sv.process_video(
    source_path="traffic.mp4",
    target_path="tracked_traffic.mp4",
    callback=callback
)
```

### 5.3 區域計數

```python
import numpy as np
import supervision as sv

# 定義多邊形區域（例如停車場入口）
polygon = np.array([[100, 200], [400, 200], [400, 500], [100, 500]])
zone = sv.PolygonZone(polygon=polygon)
zone_annotator = sv.PolygonZoneAnnotator(zone=zone)

# 在每一幀中：
mask = zone.trigger(detections=detections)
zone_count = mask.sum()  # 區域內物件數
annotated = zone_annotator.annotate(scene=frame)
```

### 5.4 線段越界計數

```python
import supervision as sv

line_start = sv.Point(x=0, y=300)
line_end = sv.Point(x=800, y=300)
line_zone = sv.LineZone(start=line_start, end=line_end)

# 在每一幀中（需要 tracker_id）：
line_zone.trigger(detections=tracked_detections)
in_count = line_zone.in_count
out_count = line_zone.out_count
```

### 5.5 小物體偵測（切片推論）

```python
import supervision as sv
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

def inference_callback(image_slice: np.ndarray) -> sv.Detections:
    results = model(image_slice)[0]
    return sv.Detections.from_ultralytics(results)

slicer = sv.InferenceSlicer(callback=inference_callback)
detections = slicer(image)  # 自動切片、推論、合併
```

### 5.6 儲存偵測結果

```python
import supervision as sv

# CSV 格式
with sv.CSVSink("detections.csv") as sink:
    for frame in sv.get_video_frames_generator("video.mp4"):
        detections = run_model(frame)
        sink.append(detections, custom_data={"frame": frame_idx})

# JSON 格式
with sv.JSONSink("detections.json") as sink:
    for frame in frames:
        sink.append(detections)
```

### 5.7 模型基準測試

```python
import supervision as sv

# 載入測試資料集
dataset = sv.DetectionDataset.from_coco(
    images_directory_path="test/images",
    annotations_path="test/annotations.json"
)

# 計算 mAP
map_metric = sv.MeanAveragePrecision()
for path, image, target in dataset:
    predictions = run_model(image)
    map_metric.update(predictions, target)

result = map_metric.compute()
print(f"mAP@50: {result.map50:.4f}")
print(f"mAP@50:95: {result.map50_95:.4f}")
```

---

## 6. 運用 AI 拓展 Supervision

### 6.1 結合 VLM 實現開放詞彙偵測

不再受限於固定類別，用自然語言描述要找的物體：

```python
import supervision as sv
from transformers import AutoProcessor, AutoModelForCausalLM

# 使用 Florence-2 做開放詞彙偵測
processor = AutoProcessor.from_pretrained("microsoft/Florence-2-large")
model = AutoModelForCausalLM.from_pretrained("microsoft/Florence-2-large")

prompt = "<OD>"  # Object Detection 任務
inputs = processor(text=prompt, images=image, return_tensors="pt")
outputs = model.generate(**inputs)
result = processor.batch_decode(outputs, skip_special_tokens=False)[0]
parsed = processor.post_process_generation(result, task=prompt, image_size=image.size)

detections = sv.Detections.from_vlm(
    vlm=sv.VLM.FLORENCE_2,
    result=parsed,
    resolution_wh=image.size
)
```

### 6.2 SAM (Segment Anything) 自動分割

```python
import supervision as sv
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

sam = sam_model_registry["vit_h"](checkpoint="sam_vit_h.pth")
mask_generator = SamAutomaticMaskGenerator(sam)
sam_result = mask_generator.generate(image)

detections = sv.Detections.from_sam(sam_result)

# 視覺化分割結果
mask_annotator = sv.MaskAnnotator()
annotated = mask_annotator.annotate(scene=image.copy(), detections=detections)
```

### 6.3 結合 Gemini 做智慧視覺分析

```python
import supervision as sv
import google.generativeai as genai

# Gemini 2.5 支援直接輸出邊界框
model = genai.GenerativeModel("gemini-2.5-flash")
response = model.generate_content([
    image,
    "Detect all vehicles in this image. Return bounding boxes."
])

detections = sv.Detections.from_vlm(
    vlm=sv.VLM.GEMINI,
    result=response,
    resolution_wh=(image_w, image_h)
)
```

### 6.4 建構 AI 驅動的智慧監控系統

```python
import supervision as sv
from ultralytics import YOLO
import openai

model = YOLO("yolov8n.pt")
tracker = sv.ByteTrack()
zone = sv.PolygonZone(polygon=danger_area_polygon)

def analyze_frame(frame, index):
    detections = sv.Detections.from_ultralytics(model(frame)[0])
    detections = tracker.update_with_detections(detections)

    # 區域入侵偵測
    in_zone = detections[zone.trigger(detections)]

    if len(in_zone) > 0:
        # 用 LLM 分析情境
        alert = analyze_with_llm(frame, in_zone)
        send_alert(alert)

    return annotate(frame, detections)
```

### 6.5 自定義 Annotator 擴展

```python
import supervision as sv
import numpy as np

class DangerLevelAnnotator:
    """根據 AI 風險評估結果，用不同顏色標註危險等級"""

    def annotate(self, scene, detections, risk_scores):
        for i, (box, score) in enumerate(zip(detections.xyxy, risk_scores)):
            color = self._score_to_color(score)
            x1, y1, x2, y2 = box.astype(int)
            cv2.rectangle(scene, (x1, y1), (x2, y2), color, 2)
        return scene

    def _score_to_color(self, score):
        if score > 0.8: return (0, 0, 255)    # 紅：高危
        if score > 0.5: return (0, 165, 255)   # 橙：中危
        return (0, 255, 0)                      # 綠：低危
```

### 6.6 多模型流水線 (Ensemble)

```python
import supervision as sv
from ultralytics import YOLO

# 多模型融合提高準確率
model_a = YOLO("yolov8n.pt")
model_b = YOLO("yolov8s.pt")

det_a = sv.Detections.from_ultralytics(model_a(image)[0])
det_b = sv.Detections.from_ultralytics(model_b(image)[0])

# 合併 + NMS 去重
merged = sv.Detections.merge([det_a, det_b])
final = merged.with_nms(threshold=0.5)
```

### 6.7 結合 CLIP 做零樣本分類

```python
import supervision as sv
import clip
import torch

# 先用偵測模型找到物體，再用 CLIP 分類
detections = sv.Detections.from_ultralytics(model(image)[0])
crops = [sv.crop_image(image, box) for box in detections.xyxy]

# CLIP 零樣本分類每個裁切
clip_model, preprocess = clip.load("ViT-B/32")
text_labels = ["cat", "dog", "bird", "car", "person"]
text_tokens = clip.tokenize(text_labels)

for crop in crops:
    image_input = preprocess(crop).unsqueeze(0)
    with torch.no_grad():
        logits = clip_model(image_input, text_tokens)[0]
    predicted_label = text_labels[logits.argmax()]
```

### 6.8 即時串流 + AI 分析

```python
from inference import InferencePipeline
import supervision as sv

tracker = sv.ByteTrack()
heatmap = sv.HeatMapAnnotator()

def on_prediction(predictions, frame):
    detections = sv.Detections.from_inference(predictions)
    detections = tracker.update_with_detections(detections)

    annotated = heatmap.annotate(scene=frame.copy(), detections=detections)
    cv2.imshow("Live", annotated)

# RTSP 攝影機串流
pipeline = InferencePipeline.init_with_custom_logic(
    video_reference="rtsp://camera_ip:554/stream",
    on_video_frame=lambda f, _: model.infer(f),
    on_prediction=on_prediction,
)
pipeline.start()
```

---

## 7. 實戰應用場景

### 場景對應表

| 應用場景 | 使用的模組 | AI 模型建議 |
|----------|-----------|------------|
| **交通流量分析** | LineZone + ByteTrack + TraceAnnotator | YOLOv8/v11 |
| **停車場管理** | PolygonZone + 計數 | YOLOv8 + CLIP |
| **工安監控** | PolygonZone + LLM 告警 | YOLO + Gemini/GPT-4V |
| **零售人流分析** | HeatMapAnnotator + ByteTrack | YOLOv8-pose |
| **隱私保護** | BlurAnnotator / PixelateAnnotator | 人臉偵測模型 |
| **品質檢測** | InferenceSlicer + MaskAnnotator | 自訓練 YOLO + SAM |
| **無人機航拍** | InferenceSlicer（小物體）+ 追蹤 | YOLOv8-s + ByteTrack |
| **醫學影像** | MaskAnnotator + 資料集工具 | SAM Medical + 自訓練模型 |
| **文件分析** | EasyOCR 連接器 + 區域偵測 | EasyOCR + Florence-2 |
| **運動分析** | KeyPoints + TraceAnnotator | YOLOv8-pose |
| **車速估測** | 透視變換 + ByteTrack | YOLOv8 |

### 完整資料流

```
輸入源 (圖片/影片/串流)
    ↓
AI 模型推論 (YOLO / SAM / Florence-2 / Gemini / ...)
    ↓
sv.Detections.from_*()  ← 統一轉換
    ↓
過濾 / NMS / 追蹤 / 區域觸發
    ↓
標註器視覺化 / CSV-JSON 匯出 / LLM 分析 / 告警
    ↓
輸出 (圖片 / 影片 / 串流 / 資料檔)
```

---

## 總結

**Supervision 的核心價值在於：它不是一個 AI 模型，而是連接「AI 模型」與「實際應用」的橋梁。**

- **用它**：當你需要將任何 CV 模型的輸出視覺化、追蹤、計數、分析時
- **擴展它**：結合 VLM（Florence-2, Gemini, Qwen）實現開放詞彙偵測；結合 LLM 做智慧分析和告警；多模型 Ensemble 提升準確度
- **它的優勢**：模型無關、API 一致、元件可組合、社區活躍（15k+ stars）
