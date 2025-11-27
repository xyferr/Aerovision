# AeroVision - Radar Object Classification System

A web-based application for classifying aerial and ground objects from Range-Doppler (RD) radar images using a CNN + Temporal Attention Network architecture.

---

## 👥 Team

| Role | Name |
|------|------|
| **Lead ML & Backend Dev** | Rohit Yadav |
| **ML Dev** | Shreyansh Rao |
| **Mentor** | Dr. Jaishree Jain |

---

## 🖼️ Demo

<table>
  <tr>
    <td align="center"><strong>Landing Page</strong></td>
    <td align="center"><strong>Upload Image & Data</strong></td>
    <td align="center"><strong>Classification Result</strong></td>
  </tr>
  <tr>
    <td><img src="Project/images/Screenshot%202025-11-27%20092737.png" width="280"/></td>
    <td><img src="Project/images/Screenshot%202025-11-27%20092802.png" width="280"/></td>
    <td><img src="Project/images/Screenshot%202025-11-27%20092841.png" width="280"/></td>
  </tr>
</table>

---

## 🎯 Features

- **4-Class Object Classification**
  - 🚁 Drone (UAVs)
  - 🐦 Bird
  - ✈️ Aircraft
  - 🚗 Ground Vehicle

- **Jamming Detection** - Identifies signal jamming attacks

- **Attention Visualization** - Shows which frames contributed most to the classification

## 🏗️ Architecture

Based on the research paper: *Robust Radar-Based Object Classification with Jamming Resilience*

```
Input (RD Image Sequence)
         │
         ▼
┌─────────────────────┐
│  CNN Feature        │  Extract spatial features from each frame
│  Extractor          │
└─────────────────────┘
         │
         ▼
┌─────────────────────┐
│  Temporal Attention │  Weigh importance of each frame
│  Mechanism          │
└─────────────────────┘
         │
         ▼
┌─────────────────────┐
│  Dual-Head          │
│  Classifier         │
│  ┌─────┐ ┌─────┐   │
│  │Class│ │Jam  │   │  Two parallel output heads
│  │Head │ │Head │   │
│  └─────┘ └─────┘   │
└─────────────────────┘
         │
         ▼
    Classification + Jamming Detection Result
```

## 📁 Project Structure

```
Project/
├── frontend/
│   ├── index.html      # Landing page with upload interface
│   ├── styles.css      # Styling
│   └── app.js          # Frontend JavaScript
│
├── backend/
│   ├── main.py         # FastAPI application
│   ├── schemas.py      # Pydantic models
│   ├── ml_pipeline.py  # ML inference pipeline
│   └── __init__.py
│
├── models/             # (For trained model weights - to be added)
│
├── run.py              # Application entry point
├── requirements.txt    # Python dependencies
└── README.md
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
cd Project
pip install -r requirements.txt
```

### 2. Run the Application

```bash
python run.py
```

Or with auto-open browser:

```bash
python run.py --open
```

### 3. Open in Browser

Navigate to [http://localhost:8000](http://localhost:8000)

## 📡 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Serve frontend |
| `/api/health` | GET | Health check |
| `/api/classify` | POST | Classify uploaded files |
| `/api/batch-classify` | POST | Batch classification |
| `/api/classes` | GET | Get available classes |
| `/api/model-info` | GET | Get model information |

### Classification Request Example

```bash
curl -X POST "http://localhost:8000/api/classify" \
  -F "files=@radar_image.png" \
  -F "data_type=image"
```

### Response Format

```json
{
  "predicted_class": "Drone",
  "confidence": 0.87,
  "is_jammed": false,
  "jamming_probability": 0.12,
  "probabilities": {
    "drone": 0.87,
    "bird": 0.08,
    "aircraft": 0.03,
    "vehicle": 0.02
  },
  "attention_weights": [0.15, 0.22, 0.45, 0.78, 0.92]
}
```

## 📊 Supported Input Formats

### Images (Range-Doppler)
- PNG, JPG, JPEG, BMP

### Radar Data
- CSV (comma-separated values)
- NPY (NumPy arrays)
- JSON (structured data)

## 🔧 ML Pipeline (To Be Implemented)

The ML pipeline is currently a placeholder that returns mock results. To integrate a trained model:

1. **Train the model** using the architecture described in the research paper
2. **Save the weights** to `models/` directory
3. **Update `ml_pipeline.py`**:
   - Implement `load_model()` method
   - Implement `_run_inference()` method

### Key Components

- `CNNFeatureExtractor`: Extracts spatial features using Conv2D layers
- `TemporalAttention`: Computes attention weights over frame sequence
- `DualHeadClassifier`: Parallel classification and jamming detection heads

## 📈 Performance Targets

Based on the research paper (at -10 dB SNR):

| Metric | Target |
|--------|--------|
| Classification Accuracy | ~89% |
| Classification F1-Score | ~88% |
| Jamming Detection ROC-AUC | ~98% |

## 🛠️ Development

### Running in Development Mode

The server automatically reloads on file changes:

```bash
python run.py
```

### Running Tests

```bash
# TODO: Add test suite
pytest tests/
```

## 📝 License

MIT License

## 🔗 References

- Research Paper: *Robust Radar-Based Object Classification with Jamming Resilience using CNN + Temporal Attention Network*
- Dataset: RADIATE (RAdar Dataset In Adverse weaThEr)
