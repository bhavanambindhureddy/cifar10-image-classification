# CIFAR-10 Image Classification using Deep Learning

This project implements an end-to-end machine learning pipeline for image classification using the CIFAR-10 dataset. It covers data preprocessing (ETL), exploratory data analysis (EDA), baseline CNN modeling, data augmentation, and transfer learning using a pretrained MobileNetV2 model.

---

## Dataset
- **CIFAR-10**
- 60,000 RGB images (32×32)
- 10 balanced classes:
  airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck

---

## ⚙️ Project Workflow

### 1️. ETL (Extract, Transform, Load)
- Loaded CIFAR-10 using TensorFlow datasets
- Normalized pixel values to range [0, 1]
- Flattened labels and applied one-hot encoding

### 2️ EDA (Exploratory Data Analysis)
- Visualized sample images
- Verified balanced class distribution
- Analyzed visually similar class confusion (e.g., cat vs dog)

### 3️ Baseline CNN
- Custom CNN built using Keras
- Achieved moderate accuracy but showed overfitting

### 4️ CNN with Data Augmentation
- Applied rotation, shifting, and horizontal flipping
- Improved generalization but limited by shallow architecture

### 5️ Transfer Learning (MobileNetV2)
- Used ImageNet pretrained MobileNetV2
- Resized CIFAR images to 96×96
- Achieved highest test accuracy (~80%+)

---

## 📊 Model Comparison

| Model | Test Accuracy |
|------|---------------|
| Baseline CNN | ~73% |
| CNN + Data Augmentation | ~69.7% |
| Transfer Learning (MobileNetV2) | ~80%+ |

---

## 🛠 Tech Stack
- Python 3.10
- TensorFlow / Keras
- NumPy, Matplotlib, Seaborn
- Scikit-learn
- VS Code, GitHub

---

## 📈 Evaluation
- Accuracy and loss curves
- Confusion matrix
- Misclassified image analysis

---

## Key Takeaways
- Data augmentation improves robustness but requires sufficient model capacity
- Transfer learning significantly outperforms custom CNNs on small datasets
- Pretrained models are highly effective for real-world image classification

---

##  Future Improvements
- Hyperparameter tuning
- Fine-tuning pretrained layers
- Model deployment using FastAPI or Streamlit
