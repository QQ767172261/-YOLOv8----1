使用深度学习框架目标检测算法YOLOv8模型训练无人机小目标检测数据集  进行无人机识别、低空安防、反无人机系统等应用
以下文字及代码仅供参考学习使用。

**数据集描述：
无人机小目标检测数据集，yolo格式  已经划分好训练，验证，测试可直接使用，13000张**
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/01a0035f858a401985a999b905e9c927.png)
 **无人机小目标检测数据集**， **13000张图像**，已经划分好训练集、验证集和测试集，是 **YOLO 格式**，。这类数据集非常适合用于无人机识别、低空安防、反无人机系统等应用。

---

## ✅ 一、数据集结构（YOLO 格式）

标准的 YOLO 数据集目录结构如下：

```
drone_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── data.yaml
```

---

## 📁 二、`data.yaml` 文件内容（示例）

假设你的目标类别为 **1类：无人机（drone）**

```yaml
train: ./drone_dataset/images/train
val: ./drone_dataset/images/val
test: ./drone_dataset/images/test

nc: 1
names: ['drone']
```

---

## 🧰 三、环境准备

### 1. 安装 CUDA 驱动

确保 NVIDIA 显卡驱动支持 CUDA。你可以通过以下命令查看驱动版本：

```bash
nvidia-smi
```

安装对应版本的 CUDA Toolkit（如 CUDA 11.8）：

- 官网：https://developer.nvidia.com/cuda-downloads

---

### 2. 安装 Anaconda

推荐使用 Miniconda：

- 官网：https://docs.conda.io/en/latest/miniconda.html

创建虚拟环境：

```bash
conda create -n drone_detection python=3.9
conda activate drone_detection
```

---

### 3. 安装依赖项

```bash
pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu118
pip install ultralytics opencv-python matplotlib numpy
```

---

## 🏋️‍♂️ 四、使用 YOLOv8 训练模型

### 1. 下载 YOLOv8 官方预训练模型

```bash
# 下载 YOLOv8s 预训练权重
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8s.pt
```

### 2. 开始训练

```python
from ultralytics import YOLO

# 加载预训练模型
model = YOLO('yolov8s.pt')

# 开始训练
results = model.train(
    data='drone_dataset/data.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    device=0,
    project='drone_detection',
    name='yolov8s_drone',
    save=True,
    save_period=5,
    pretrained=True,
    cache=True,
    optimizer='AdamW',
    lr0=0.001,
    lrf=0.01,
    cos_lr=True,
    augment=True,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=0,
    translate=0.1,
    scale=0.5,
    shear=0,
    perspective=0.0001,
    flipud=0.5,
    fliplr=0.5,
    mosaic=1.0,
    mixup=0.2
)
```

或使用命令行方式训练：

```bash
yolo train data=drone_dataset/data.yaml model=yolov8s.pt epochs=100 imgsz=640 batch=16 device=0
```

---

## 🔍 五、推理代码（图像 / 视频 / 摄像头）

### 1. 单张图像推理

```python
from ultralytics import YOLO
import cv2

# 加载训练好的模型
model = YOLO('runs/detect/yolov8s_drone/weights/best.pt')

# 图像推理
results = model('test_images/drone_1.jpg')

# 显示结果
for r in results:
    im = r.plot()
    cv2.imshow('Detection', im)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
```

### 2. 实时摄像头检测

```python
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)
    for r in results:
        annotated_frame = r.plot()
        cv2.imshow('YOLOv8 Detection', annotated_frame)

    if cv2.waitKey(1) == 27:  # Press ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
```

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/cdc284d40eea48acadf15782e7d880a1.png)

## 📊 六、评估模型性能

```python
from ultralytics import YOLO

# 加载模型
model = YOLO('runs/detect/yolov8s_drone/weights/best.pt')

# 在验证集上评估
metrics = model.val(data='drone_dataset/data.yaml')

# 输出指标
print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)
print("Precision:", metrics.box.precision)
print("Recall:", metrics.box.recall)
```

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d4311104154d4c8e93493fb4c8c6fd0e.png)

## 📦 七、结果保存（图像、视频、JSON）

### 1. 保存检测图像

```python
results = model('test_images/drone_1.jpg')
for r in results:
    im = r.plot()
    cv2.imwrite('output/drone_result.jpg', im)
```

### 2. 保存视频检测结果

```python
cap = cv2.VideoCapture('test_videos/drone_video.mp4')
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('output/drone_result.mp4', fourcc, fps, (w, h))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    results = model(frame)
    for r in results:
        annotated_frame = r.plot()
        out.write(annotated_frame)
        cv2.imshow('Detection', annotated_frame)
        if cv2.waitKey(1) == 27:
            break

cap.release()
out.release()
cv2.destroyAllWindows()
```

### 3. 保存检测结果为 JSON 文件

```python
import json

def save_detection_json(results, filename):
    detection_list = []
    for r in results:
        for box in r.boxes:
            cls = int(box.cls)
            conf = float(box.conf)
            xyxy = box.xyxy.tolist()
            detection_list.append({
                "class_id": cls,
                "class_name": model.names[cls],
                "confidence": conf,
                "bbox": xyxy
            })
    with open(filename, 'w') as f:
        json.dump(detection_list, f, indent=4)

# 使用示例
results = model('test_images/rice_1.jpg')
save_detection_json(results, 'output/drone_result.json')
```

---

以上文字及代码仅供参考学习使用。
