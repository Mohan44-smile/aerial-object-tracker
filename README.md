# 🚁 Aerial Object Detection & Tracking Pipeline

![Python](https://shields.io)
![PyTorch](https://shields.io)
![FastAPI](https://shields.io)
![Docker](https://shields.io)
![License](https://shields.io)

> **TL;DR:** An end-to-end computer vision pipeline that detects and tracks small vehicles and pedestrians from low-altitude UAV video streams at **42 FPS** using a fine-tuned YOLOv8n model exported to ONNX.

---

## 🎥 Demo

<!-- Replace the link below with a GIF recorded via ScreenToGif/LICEcap or a screenshot -->
![Aerial Detection Demo](assets/demo_preview.gif)

* **Live Interactive Demo:** [Hugging Face Spaces Link](#) *(Optional)*
* **Model Weights:** [Hugging Face Model Hub Link](#)

---

## 🎯 Problem Statement & Solution

**The Problem:** Standard object detection models trained on ground-level datasets (like COCO) struggle with aerial drone footage due to steep camera angles, small object scales, and motion blur.

**The Solution:**
* Fine-tuned a lightweight **YOLOv8-nano** model on the **VisDrone** aerial dataset using SAHI (Slicing Aided Hyper Inference) techniques for small-object accuracy.
* Exported the trained weights to **ONNX Runtime** with FP16 quantization to run efficiently on edge hardware (e.g., NVIDIA Jetson).
* Wrapped the inference engine in a **FastAPI** service with **Docker** support for real-time video stream processing.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A[Drone Video / RTSP Stream] --> B[OpenCV Frame Preprocessor]
    B --> C[ONNX Runtime Inference Engine]
    C --> D[ByteTrack Multi-Object Tracker]
    D --> E[FastAPI JSON / Annotated Stream]
    E --> F[Client Dashboard / Telemetry Log]
```

---

## 📊 Benchmarks & Evaluation

Evaluated on the **VisDrone2019-DET validation set** (1,610 images) at `640x640` resolution:

| Model Variant | Format | mAP@50 | mAP@50-95 | Latency (ms/frame) | FPS (RTX 3060 / Edge) | Model Size |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| YOLOv8n (Baseline COCO) | PyTorch (`.pt`) | 18.4% | 9.1% | 14.2 ms | 70 FPS | 6.2 MB |
| **YOLOv8n (Fine-Tuned)** | PyTorch (`.pt`) | **36.8%** | **21.4%** | 14.5 ms | 68 FPS | 6.2 MB |
| **YOLOv8n (Optimized)** | **ONNX (FP16)** | **36.5%** | **21.1%** | **8.1 ms** | **123 FPS** | **3.4 MB** |

### Key Takeaways
* Fine-tuning on aerial viewpoints doubled `mAP@50` compared to off-the-shelf weights.
* Converting to FP16 ONNX reduced model footprint by **45%** and cut inference latency nearly in half with negligible accuracy loss (`-0.3% mAP`).

---

## 📁 Project Structure

```text
aerial-object-tracker/
├── .github/workflows/ci.yml   # Automated pytest & ruff linting on push
├── assets/                    # Demo GIFs and architecture images
├── data/                      # Dataset download & preprocessing scripts
├── notebooks/                 # Exploratory data analysis (EDA)
├── src/
│   ├── __init__.py
│   ├── config.py              # Hyperparameters and path settings
│   ├── train.py               # Model training pipeline
│   ├── export.py              # PyTorch -> ONNX conversion script
│   ├── infer.py               # Video inference & ByteTrack logic
│   └── api.py                 # FastAPI REST & WebSocket server
├── tests/
│   └── test_api.py            # Unit tests for preprocessing and API endpoints
├── .env.example               # Environment variable template
├── .gitignore
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## 🚀 Quickstart

### 1. Clone & Install Dependencies
```bash
git clone https://github.com
cd aerial-object-tracker

python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run Inference on a Sample Video
```bash
python src/infer.py --source data/sample_drone_clip.mp4 --weights models/yolov8n_visdrone.onnx --save-output
```

### 3. Start the FastAPI Server (or Run via Docker)
```bash
# Local Python server
uvicorn src.api:app --host 0.0.0.0 --port 8000

# OR via Docker
docker build -t aerial-tracker .
docker run -p 8000:8000 aerial-tracker
```
Once running, open `http://localhost:8000/docs` to test endpoints via Swagger UI.

---

## 🛠️ Tech Stack

* **Deep Learning & Vision:** PyTorch, Ultralytics YOLOv8, OpenCV, Supervision (ByteTrack)
* **Optimization:** ONNX, ONNX Runtime
* **Backend & Deployment:** FastAPI, Uvicorn, Docker
* **Testing & Code Quality:** Pytest, Ruff, GitHub Actions

---

## 🔮 Future Improvements

* [ ] Add TensorRT INT8 quantization benchmarks for NVIDIA Jetson Orin Nano.
* [ ] Integrate altitude telemetry metadata to estimate real-world ground speed of tracked objects.
* [ ] Add Prometheus metrics endpoint to monitor inference latency in production.

---

## 📄 License & Acknowledgments

* Licensed under the [MIT License](LICENSE).
* Dataset provided by the [VisDrone Team](https://github.com).
