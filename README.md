# Real vs Fake Audio Detection

## Overview

This project focuses on detecting whether a speech audio clip is **real (human)** or **fake (AI-generated)**. With the rapid advancement of speech synthesis and voice cloning technologies, distinguishing between authentic and synthetic audio has become increasingly important for applications such as fraud detection, media verification, and voice authentication.

We approach this as a **binary classification problem**, comparing multiple baseline models and proposing a **Hybrid Dual-Branch Model** that combines handcrafted acoustic features with deep learning representations.

---

## Key Features

* Binary classification: **Real vs Fake Audio**
* Comparison of multiple models:

  * Logistic Regression
  * Support Vector Machine (SVM)
  * XGBoost
  * Convolutional Neural Network (CNN)
* Proposed **Hybrid Dual-Branch Model**
* Uses both:

  * Handcrafted acoustic features (MFCC, spectral features, etc.)
  * Log-Mel spectrograms
* Evaluated on:

  * **ASVspoof 2019 (DF)** dataset

---

## Model Architecture

### 1. CNN Model

* Input: Log-Mel Spectrogram
* Learns time-frequency patterns from audio
* Saved model:

  * `best_cnn_full.pth`

### 2. Hybrid Dual-Branch Model

* **Branch 1:** Handcrafted acoustic features → Dense layers

* **Branch 2:** Log-Mel spectrogram → CNN

* Outputs are concatenated and passed to final classifier

* Saved model:

  * `best_hybrid_model.pth`


---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/RaghulSayee/fake-audio-detection.git
cd fake-audio-detection
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

Typical dependencies:

* numpy
* pandas
* librosa
* scikit-learn
* torch
* matplotlib

---

## Data Processing

Audio preprocessing includes:

* Resampling and normalization
* Padding/trimming to fixed length
* Feature extraction:

  * **Handcrafted features**:

    * MFCC, delta, delta-delta
    * Spectral centroid, rolloff
    * Zero-crossing rate, RMS
  * **Log-Mel spectrograms**

---

## Training the Models

To train models, run the respective notebooks:

* Baseline + feature extraction:

```bash
jupyter notebook 2019-real-vs-fake-audio-baselineClassifiers.ipynb
```

* CNN model:

```bash
jupyter notebook 2019-real-vs-fake-audio-cnn.ipynb
```

* Hybrid model:

```bash
jupyter notebook 2019-real-vs-fake-audio-hybrid.ipynb
```

---

## Using our pretrained Models

### 1. Load the CNN Model

```python
import torch

model = torch.load("models/best_cnn_full.pth", map_location=torch.device('cpu'))
model.eval()
```

### 2. Load the Hybrid Model

```python
model = torch.load("models/best_hybrid_model.pth", map_location=torch.device('cpu'))
model.eval()
```

---

## Inference Pipeline

### Step-by-step:

1. Load audio file
2. Preprocess audio (normalize, pad/trim)
3. Extract features:

   * CNN → log-mel spectrogram
   * Hybrid → both spectrogram + handcrafted features
4. Convert to tensor
5. Pass through model
6. Interpret output:

```python
output = model(input_tensor)
prediction = torch.argmax(output, dim=1)

if prediction == 0:
    print("Real Audio")
else:
    print("Fake Audio")
```

---

## Evaluation Metrics

Models are evaluated using:

* Accuracy
* Precision
* Recall
* F1-score
* ROC-AUC
* Confusion Matrix

---

## Results & Insights

* Classical models provide strong baselines
* CNN captures complex audio patterns
* **Hybrid model performs best** by combining:

  * Low-level acoustic cues
  * High-level spectrogram features

---

## Challenges

* Highly realistic synthetic speech
* Noise and compression artifacts in real-world audio
* Generalization to unseen fake audio

---


## References

1. [A Survey on Speech Deepfake Detection, Apr 2024.](https://arxiv.org/abs/2404.13914)

2. [Deepfake-Eval-2024: A Multi-Modal In-the-Wild Benchmark of Deepfakes Circulated in 2024](https://arxiv.org/html/2503.02857v2)

3. [Generalizable Detection of Audio Deepfakes, July 2025.](https://arxiv.org/html/2507.01750v1)

4. [Spectral and Self-Supervised Features Fusion for Robust Deepfake Speech Detection in the Era of Diffusion and Codec Models (2025)](https://arxiv.org/html/2507.20417v1)

---

## Authors

* Santhosh Velayutham Venugopal
* Raghul Sayee Kuppa Anandhachary Dhinakaran

---
