<div align="center">

# 📰 Reuters Newswire Classification with Deep Learning

### Multi-Class Text Classification of News Articles into 46 Topics using TensorFlow & Keras

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white)](https://keras.io/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

</div>

---

## 📌 Overview

This project builds and trains a deep learning model that automatically classifies **Reuters newswire articles** into **46 distinct topic categories** — a classic multi-class, single-label text classification problem, and one of the standard benchmark tasks in NLP.

The notebook walks through the **complete machine learning workflow**: loading and preprocessing the data, building a neural network from scratch, training it, evaluating its performance, visualizing the results, and saving the trained model for reuse.

---

## 🎯 Project Objective

Build an Artificial Neural Network capable of reading a news article (encoded as a sequence of word indices) and predicting which of the 46 topics it belongs to — end to end, from raw dataset to a saved, reusable model.

---

## 📂 Dataset

**Reuters Newswire Topic Classification Dataset**

| Property | Value |
|---|---|
| Source | `tensorflow.keras.datasets.reuters` |
| Categories | **46** |
| Training samples | **8,982** |
| Test samples | **2,246** |
| Format | Pre-tokenized integer sequences (each word mapped to an integer index) |

```text
Input:  [1, 45, 123, 67, 891, ...]   →   Output: Topic 3
```

---

## 🧠 Model Architecture

A lightweight, fast-training feedforward architecture built around an embedding + global pooling approach rather than a heavier recurrent network:

```
Input (padded sequence, length 200)
        │
        ▼
Embedding Layer            (200, 64)   →  640,000 params
        │
        ▼
GlobalAveragePooling1D     (64,)       →  0 params
        │
        ▼
Dense (64, ReLU)           (64,)       →  4,160 params
        │
        ▼
Dense (46, Softmax)        (46,)       →  2,990 params
```

<div align="center">
<img src="images/model_summary.png" alt="Model summary" width="600"/>
</div>

**Total trainable parameters:** 647,150

---

## ⚙️ Training Configuration

| Setting | Value |
|---|---|
| Optimizer | Adam |
| Loss function | Sparse Categorical Crossentropy |
| Metric | Accuracy |
| Epochs | 100 |
| Validation | Held-out validation split, monitored every epoch |

---

## 📊 Results & Training Curves

### Accuracy

<div align="center">
<img src="images/accuracy.png" alt="Training and validation accuracy" width="750"/>
</div>

### Loss

<div align="center">
<img src="images/loss.png" alt="Training and validation loss" width="750"/>
</div>

### Summary

| Metric | Training | Validation |
|---|---|---|
| **Final (epoch 100)** | ~94.8% accuracy / 0.20 loss | ~81% accuracy / 1.08 loss |
| **Best validation checkpoint (~epoch 55-60)** | ~90% accuracy | ~80% accuracy / **~0.98 loss (lowest)** |

*(Validation figures are approximate, read directly from the plotted curves above.)*

### 🔍 What the curves actually show

This is worth calling out honestly rather than just reporting the final number: **the model overfits after roughly epoch 55-60.**

- Training accuracy climbs steadily all the way to ~95%, and training loss keeps falling all the way to ~0.20 — the model keeps getting better and better at the *training* data.
- Validation loss, however, **bottoms out around epoch 55-60 (~0.98) and then creeps back up** to ~1.08 by epoch 100, even though validation accuracy stays roughly flat (~80-81%) for the rest of training.
- That divergence — training loss still falling while validation loss rises — is the textbook signature of **overfitting**: past that point, the network is increasingly memorizing training-specific noise rather than learning anything that improves generalization.

**Practical takeaway:** the best-generalizing version of this model is actually the checkpoint around **epoch 55-60**, not epoch 100. Training for the full 100 epochs doesn't hurt validation accuracy much here, but it doesn't help either — and it's a good example of why relying on final-epoch accuracy alone can be misleading. This is also why `EarlyStopping` and `ModelCheckpoint` are listed below as a near-term improvement rather than a "nice to have."

---

## 💾 Saving & Loading the Model

```python
# Save
model.save("trained_model.keras")

# Load later
from tensorflow import keras
model = keras.models.load_model("trained_model.keras")
```

---

## 🔮 Example Prediction

```python
news = "The company announced a major increase in oil exports."
# → Predicted Topic: 12
```

---

## 🚀 Getting Started

**Clone the repository**
```bash
git clone https://github.com/yourusername/Reuters-MultiClass-Classification-DeepLearning.git
cd Reuters-MultiClass-Classification-DeepLearning
```

**Install dependencies**
```bash
pip install -r requirements.txt
```

**Run**
```bash
python Reuters_Classification.py
```
Or open `Reuters_Classification.ipynb` in Jupyter/Google Colab to run it interactively.

---

## 🛠️ Tech Stack

- Python
- TensorFlow / Keras
- NumPy
- Matplotlib
- Jupyter Notebook / Google Colab

`requirements.txt`:
```
tensorflow
numpy
matplotlib
pandas
scikit-learn
```

---

## 📁 Repository Structure

```
Reuters-MultiClass-Classification-DeepLearning/
│
├── README.md
├── requirements.txt
├── Reuters_Classification.ipynb
├── Reuters_Classification.py
├── trained_model.keras
├── images/
│   ├── model_summary.png
│   ├── accuracy.png
│   └── loss.png
└── LICENSE
```

---

## 🔭 Future Improvements

- [ ] Add `EarlyStopping` / `ModelCheckpoint` to automatically stop at the best validation epoch (~55-60, per the results above) instead of running the full 100
- [ ] Add L2 regularization or increased Dropout to reduce overfitting directly, rather than just stopping earlier
- [ ] Replace the pooling-based architecture with an **LSTM** or **Bidirectional LSTM** to capture word order/context
- [ ] Try a **GRU**-based model as a lighter alternative to LSTM
- [ ] Experiment with a **Transformer**-based approach (e.g., a fine-tuned BERT model)
- [ ] Add a full **confusion matrix** and per-class **precision / recall / F1-score** breakdown across all 46 topics
- [ ] Hyperparameter tuning (embedding dimension, hidden units, learning rate)

---

## 📝 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

⭐ If you found this project useful, consider giving it a star!

</div>
