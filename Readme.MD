# 🌾 CropSense AI — Crop Type Classifier

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12+-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.22+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-D00000?style=for-the-badge&logo=keras&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**An AI-powered crop image classification system that identifies Wheat 🌾, Rice 🌱, and Other Crops 🌿 using Deep Learning and Transfer Learning (MobileNetV2).**

[Features](#-features) • [Demo](#-demo) • [Installation](#-installation) • [Usage](#-usage) • [Model](#-model-architecture) • [Dataset](#-dataset) • [Results](#-results)

</div>

---

## 📌 About The Project

**CropSense AI** is a university-level deep learning project that classifies crop field images into three categories using a Convolutional Neural Network with Transfer Learning. Upload any crop image and the system instantly predicts the crop type along with a confidence percentage through a beautiful Streamlit web interface.

### 🎯 Problem Statement
Farmers and agricultural researchers need a fast, automated way to identify crop types from field images. Manual identification is time-consuming and requires domain expertise. CropSense AI solves this with an AI model that classifies crops in under a second.

### 💡 Solution
A MobileNetV2-based deep learning model trained on crop images that:
- Accepts any crop field image as input
- Predicts crop type with confidence score
- Provides an easy-to-use web interface

---

## ✨ Features

- ✅ **3-Class Classification** — Wheat, Rice, and Other Crops
- ✅ **Transfer Learning** — MobileNetV2 pretrained on ImageNet
- ✅ **Two-Phase Training** — Feature extraction + Fine-tuning
- ✅ **Data Augmentation** — Rotation, flip, zoom, brightness
- ✅ **Beautiful Web UI** — Dark-themed Streamlit app
- ✅ **Confidence Scores** — Per-class probability bars
- ✅ **CLI Prediction Tool** — Quick terminal-based testing
- ✅ **Evaluation Reports** — Confusion matrix + training history plots
- ✅ **Demo Mode** — Works even without a trained model

---

## 🖥️ Demo

```
Uploaded Image : rice_field.jpg
Prediction     : Rice 🌱
Confidence     : 92.3%

Class Probabilities:
  🌱 Rice    ████████████████████  92.3%
  🌿 Others  ███                    5.4%
  🌾 Wheat   ██                     2.3%
```

---

## 📁 Project Structure

```
crop_classifier/
│
├── 📄 app.py                  # Streamlit web application
├── 📄 train_model.py          # Model training pipeline
├── 📄 predict.py              # CLI prediction tool
├── 📄 prepare_dataset.py      # Dataset preparation
├── 📄 requirements.txt        # Python dependencies
├── 📄 README.md               # Project documentation
│
├── 📁 dataset/                # Image dataset
│   ├── 📁 wheat/              # Wheat images
│   ├── 📁 rice/               # Rice images
│   └── 📁 others/             # Other crop images
│
├── 📁 models/                 # Auto-created after training
│   ├── crop_classifier.h5     # Trained model
│   ├── class_indices.json     # Class label mapping
│   └── training_log.csv       # Training metrics
│
└── 📁 plots/                  # Auto-created after training
    ├── confusion_matrix.png   # Evaluation heatmap
    └── training_history.png   # Accuracy & loss curves
```

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.8+ |
| Deep Learning | TensorFlow 2.12 / Keras |
| Base Model | MobileNetV2 (ImageNet weights) |
| Image Processing | OpenCV, Pillow |
| Data Handling | NumPy, Pandas |
| Visualization | Matplotlib, Seaborn |
| Web App | Streamlit |
| Evaluation | Scikit-learn |

---

## ⚙️ Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager
- 4GB RAM minimum

### Step 1 — Clone the Repository
```bash
git clone https://github.com/your-username/crop-type-classifier.git
cd crop-type-classifier
```

### Step 2 — Create Virtual Environment
```bash
# Create
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Mac/Linux)
source venv/bin/activate
```

### Step 3 — Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 Usage

### 1. Prepare Dataset
```bash
# Generate synthetic demo dataset (for testing)
python prepare_dataset.py
```

Or add your own images:
```
dataset/
├── wheat/    ← paste wheat images here (.jpg / .png)
├── rice/     ← paste rice images here
└── others/   ← paste other crop images here
```
> 💡 Recommended: **100+ images per class** for good accuracy.

### 2. Train the Model
```bash
# Transfer Learning with MobileNetV2 (recommended)
python train_model.py

# Custom CNN from scratch (faster, lighter)
python train_model.py --cnn
```

### 3. Launch Web App
```bash
streamlit run app.py
```
Open your browser at 👉 **http://localhost:8501**

### 4. CLI Prediction (Optional)
```bash
# Basic prediction
python predict.py --image path/to/crop.jpg

# Top-3 predictions
python predict.py --image path/to/crop.jpg --top3

# With visualization chart
python predict.py --image path/to/crop.jpg --top3 --viz
```

---

## 🧠 Model Architecture

### Transfer Learning Pipeline (MobileNetV2)

```
Input Image (224 × 224 × 3)
         ↓
MobileNetV2 Base (pretrained on ImageNet)
  └── Phase 1: Frozen (feature extractor)
  └── Phase 2: Last 30 layers unfrozen (fine-tuning)
         ↓
GlobalAveragePooling2D
         ↓
Dense(256) → ReLU → BatchNorm → Dropout(0.4)
         ↓
Dense(128) → ReLU → Dropout(0.3)
         ↓
Dense(3) → Softmax
         ↓
[Wheat 🌾 | Rice 🌱 | Others 🌿]
```

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Loss Function | Categorical Crossentropy |
| Phase 1 LR | 0.001 |
| Phase 2 LR | 0.00001 |
| Batch Size | 16 |
| Phase 1 Epochs | 20 |
| Phase 2 Epochs | 10 |
| Input Size | 224 × 224 |
| Train/Val Split | 80% / 20% |

### Data Augmentation

| Technique | Value |
|-----------|-------|
| Rotation | ±30° |
| Width Shift | ±15% |
| Height Shift | ±15% |
| Zoom | ±20% |
| Horizontal Flip | Enabled |
| Brightness | 0.7× – 1.3× |

---

## 📊 Dataset

### Recommended Sources
- 🌐 [Kaggle — Agriculture Crop Images](https://www.kaggle.com/datasets/aman2000jaiswal/agriculture-crop-images)
- 🌐 [Kaggle — Crop Disease Dataset](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset)
- 🌐 [PlantVillage Dataset](https://www.kaggle.com/datasets/emmarex/plantdisease)

### Dataset Structure
```
dataset/
├── wheat/
│   ├── wheat_001.jpg
│   ├── wheat_002.jpg
│   └── ...  (100+ recommended)
├── rice/
│   ├── rice_001.jpg
│   └── ...  (100+ recommended)
└── others/
    ├── crop_001.jpg
    └── ...  (100+ recommended)
```

---

## 📈 Results

### Expected Accuracy by Dataset Size

| Images per Class | Expected Accuracy |
|-----------------|------------------|
| 50 (synthetic) | ~65–75% |
| 100 | ~75–82% |
| 500 | ~85–90% |
| 1000+ | ~92–96% |

### Evaluation Outputs
After training, these files are auto-generated:

- `plots/confusion_matrix.png` — Heatmap of true vs predicted labels
- `plots/training_history.png` — Accuracy and loss curves over epochs
- `models/training_log.csv` — Epoch-wise metrics log

---

## 🖥️ Running on Google Colab

```python
# Step 1 — Install dependencies
!pip install tensorflow streamlit numpy pandas matplotlib seaborn scikit-learn pillow opencv-python -q

# Step 2 — Upload project files
from google.colab import files
files.upload()  # upload app.py, train_model.py, predict.py, prepare_dataset.py

# Step 3 — Prepare dataset
!python prepare_dataset.py

# Step 4 — Train model
!python train_model.py

# Step 5 — Run Streamlit with ngrok
!pip install pyngrok -q
import subprocess, threading, time
from pyngrok import ngrok

thread = threading.Thread(target=lambda: subprocess.run(
    ["streamlit", "run", "app.py", "--server.port", "8501", "--server.headless", "true"]
))
thread.daemon = True
thread.start()
time.sleep(4)
print(ngrok.connect(8501))
```

---

## ⚠️ Troubleshooting

| Problem | Fix |
|---------|-----|
| `streamlit not recognized` | Run `pip install streamlit` then `python -m streamlit run app.py` |
| `No module named tensorflow` | Run `pip install -r requirements.txt` with venv active |
| `Model .h5 not found` | Run `python train_model.py` before launching the app |
| `dataset/ not found` | Run `python prepare_dataset.py` first |
| Scripts disabled (Windows) | Run `Set-ExecutionPolicy RemoteSigned -Scope CurrentUser` |
| Port 8501 in use | Run `streamlit run app.py --server.port 8502` |
| Low accuracy | Use real images (100+ per class) instead of synthetic ones |
| Out of memory | Reduce `batch_size` to `8` in `train_model.py` |

---

## 🔮 Future Enhancements

- [ ] Multi-class classification (10+ crop types)
- [ ] Real-time camera detection using OpenCV
- [ ] NDVI satellite image support
- [ ] Crop disease detection integration
- [ ] Crop yield prediction module
- [ ] Mobile app (Flutter / React Native)
- [ ] Cloud deployment (HuggingFace Spaces / Render)
- [ ] Weather + soil-based prediction

---

## 📋 Requirements

```
tensorflow>=2.12.0
keras>=2.12.0
numpy>=1.23.0
pandas>=1.5.0
matplotlib>=3.6.0
seaborn>=0.12.0
scikit-learn>=1.2.0
Pillow>=9.4.0
opencv-python>=4.7.0
streamlit>=1.22.0
```

---

## 🤝 Contributing

Contributions are welcome! Here's how:

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

Distributed under the **MIT License**. See `LICENSE` for more information.

---

## 👨‍💻 Author

**Your Name**
- GitHub: [@your-username](https://github.com/your-username)
- LinkedIn: [your-linkedin](https://linkedin.com/in/your-linkedin)
- Email: your.email@example.com

---

## 🙏 Acknowledgements

- [TensorFlow](https://www.tensorflow.org/) — Deep learning framework
- [MobileNetV2](https://arxiv.org/abs/1801.04381) — Base model architecture
- [Streamlit](https://streamlit.io/) — Web app framework
- [Kaggle](https://www.kaggle.com/) — Dataset source
- [PlantVillage](https://plantvillage.psu.edu/) — Crop image research

---

<div align="center">

**⭐ If this project helped you, please give it a star on GitHub! ⭐**

Made with ❤️ using TensorFlow, Keras & Streamlit

</div>
