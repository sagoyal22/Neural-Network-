# Neural-Network-
This project implements and trains neural networks using **PyTorch** to classify images from the **FashionMNIST** dataset.  
It demonstrates core deep learning workflows including data loading, model construction, training loops, evaluation, and inference.

The implementation was developed as part of an artificial intelligence course and reflects practical, industry-relevant usage of PyTorch.

---

## 🔍 Problem Overview

FashionMNIST is a standard benchmark dataset consisting of 28×28 grayscale images across 10 clothing categories (e.g., T-shirt, Sneaker, Ankle Boot).

The goal is to:
- Train a neural network to correctly classify clothing images
- Compare shallow vs deeper fully connected architectures
- Evaluate performance using accuracy and cross-entropy loss

---

## ⚙️ Technical Components

### 1. Data Loading
- Uses `torchvision.datasets.FashionMNIST`
- Automatic dataset download (no manual files required)
- Normalized inputs for stable training
- Batched loading with shuffling for SGD

```python
datasets.FashionMNIST(..., download=True)

---

## ▶️ How to Run

### 1. Install dependencies
Make sure you have Python 3.8+ installed, then install PyTorch and torchvision:

```bash
pip install torch torchvision

