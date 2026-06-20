# 🚗 AI Vehicle & Number Plate Detection System

An intelligent Computer Vision system designed to detect vehicles, localize license plates, and perform Optical Character Recognition (OCR) to extract vehicle registration numbers from images.

Built using state-of-the-art YOLO object detection models and OCR pipelines, this project demonstrates an end-to-end automated Automatic Number Plate Recognition (ANPR) workflow.

---

# 📌 Project Overview

Traditional traffic monitoring and manual vehicle identification processes are inefficient, error-prone, and difficult to scale.

This project addresses these challenges by implementing an AI-powered pipeline capable of:

* Detecting vehicles in input images.
* Identifying and localizing license plates.
* Cropping detected plates automatically.
* Performing OCR on extracted plates.
* Returning structured license plate information.

The system can serve as a foundational component for:

* Smart Traffic Management Systems
* Toll Collection Automation
* Parking Management Systems
* Law Enforcement Applications
* Smart City Infrastructure
* Vehicle Access Control Systems

---

# ✨ Key Features

✅ Vehicle Detection using YOLO

✅ Automatic License Plate Localization

✅ Optical Character Recognition (OCR)

✅ End-to-End ANPR Pipeline

✅ Modular Architecture

✅ High Accuracy Detection Pipeline

✅ Extensible for Real-Time Video Processing

---

# 🏗️ Project Architecture

```text
                    Input Image
                          │
                          ▼
             +----------------------+
             | Vehicle Detection    |
             |     (YOLO Model)     |
             +----------+-----------+
                        │
                        ▼
             +----------------------+
             | License Plate        |
             | Localization         |
             +----------+-----------+
                        │
                        ▼
             +----------------------+
             | Plate Cropping       |
             +----------+-----------+
                        │
                        ▼
             +----------------------+
             | OCR Engine           |
             | Text Extraction      |
             +----------+-----------+
                        │
                        ▼
             +----------------------+
             | Structured Output    |
             +----------------------+
```

---

# 📂 Project Structure

```text
vehicle-detection/
│
├── main.py                          # Main application entry point
├── ocr_testing.py                  # OCR testing and experimentation
├── requirements.txt                # Project dependencies
│
├── detector/
│   ├── Number_plate_detector.py    # Complete ANPR pipeline
│   ├── vehicle_detector.py         # Vehicle detection logic
│   └── ocr_reader.py               # OCR extraction logic
│
├── uploads/                        # Input and output images
│
├── yolo11n.pt                      # Lightweight YOLO model
├── yolo11x.pt                      # High accuracy YOLO model
```

---

# 🧠 Core Components

## 1. vehicle_detector.py

Responsible for:

* Loading YOLO models.
* Detecting vehicles.
* Generating bounding boxes.
* Returning vehicle coordinates.

---

## 2. Number_plate_detector.py

Acts as the orchestration layer.

Responsibilities:

* Vehicle localization.
* License plate detection.
* Plate cropping.
* Pipeline coordination.

---

## 3. ocr_reader.py

Responsible for:

* Reading cropped license plates.
* Extracting alphanumeric characters.
* Returning clean registration numbers.

---

# ⚙️ System Workflow

```text
1. User provides input image.
2. YOLO model detects vehicles.
3. Vehicle regions are extracted.
4. Number plate detector localizes plates.
5. Detected plates are cropped.
6. OCR engine extracts text.
7. Registration number is returned.
```

---

# 🛠️ Technology Stack

| Layer                | Technology           |
| -------------------- | -------------------- |
| Programming Language | Python               |
| Object Detection     | YOLOv11              |
| Computer Vision      | OpenCV               |
| OCR                  | EasyOCR / OCR Engine |
| Numerical Computing  | NumPy                |
| Deep Learning        | PyTorch              |
| Model Inference      | Ultralytics          |

---

# 🚀 Installation

## Clone Repository

```bash
git clone https://github.com/Ayush999Tiwari/Ai-vehicle-and-Number-plate-detector.git
cd Ai-vehicle-and-Number-plate-detector
```

## Create Virtual Environment

```bash
python -m venv venv
```

### Windows

```bash
venv\Scripts\activate
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Running the Project

```bash
python main.py
```

---

# 📊 Sample Output

```text
Vehicle Detected : Car
License Plate Detected : True
Extracted Number : UP32AB1234
Confidence Score : 0.96
```

---

# 🔥 Future Enhancements

* Real-time video stream processing.
* Multi-camera support.
* Vehicle tracking across frames.
* Speed estimation.
* Face blurring for privacy.
* REST API deployment using FastAPI.
* Docker containerization.
* Cloud deployment on AWS/GCP.
* Monitoring dashboard integration.

---

# 🏭 Production Architecture (Future)

```text
Camera Streams
       │
       ▼
API Gateway
       │
Inference Service
       │
Message Queue
       │
Detection Workers
       │
OCR Workers
       │
Database
       │
Dashboard & Analytics
```

---

# 🎯 Conclusion

This project demonstrates the implementation of an end-to-end AI-powered Automatic Number Plate Recognition (ANPR) system using modern deep learning and computer vision techniques. The architecture is modular, extensible, and designed to evolve into a production-grade intelligent transportation solution.
