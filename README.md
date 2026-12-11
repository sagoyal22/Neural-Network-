<h1 align="center">Fashion-MNIST Neural Network Classifier</h1>
<p align="center"><strong>Comparing fully connected neural network architectures with PyTorch, supervised learning and image classification.</strong></p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3-3776AB?logo=python&amp;logoColor=white" />
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&amp;logoColor=white" />
  <img alt="Dataset" src="https://img.shields.io/badge/Dataset-Fashion--MNIST-315E98" />
  <img alt="Architecture" src="https://img.shields.io/badge/Architecture-MLP-087E8B" />
</p>

## Overview

This project implements two feedforward neural networks for classifying grayscale clothing images from Fashion-MNIST. It demonstrates the complete supervised-learning workflow: dataset loading, image preprocessing, model construction, mini-batch training, held-out test evaluation and top-three class prediction.

The implementation in [model.py](model.py) uses PyTorch and torchvision. Both networks are multilayer perceptrons (MLPs), not convolutional networks. The deeper architecture provides an opportunity to study the trade-off between model capacity and computational cost.

The repository exposes reusable functions rather than a standalone training entry point. No pretrained checkpoint, recorded epoch history or Fashion-MNIST accuracy benchmark is checked in.

## Neural network architectures

<p align="center">
  <img src="./docs/model-architectures.svg" alt="Baseline and deeper MLP architectures with verified trainable parameter counts" width="960" />
</p>

| Architecture | Baseline MLP | Deeper MLP |
| --- | --- | --- |
| Input | 1 × 28 × 28 | 1 × 28 × 28 |
| Flattened features | 784 | 784 |
| Hidden layers | 128 → 64 | 256 → 128 → 64 → 32 |
| Hidden activation | ReLU | ReLU |
| Output | 10 logits | 10 logits |
| Linear layers | 3 | 5 |
| Trainable parameters | 109,386 | 244,522 |
| Linear multiply-accumulates per image | 109,184 | 244,032 |

The deeper network has approximately 2.24 times as many trainable parameters as the baseline. Multiply-accumulate counts are derived from the weight matrix dimensions and exclude biases, activations and preprocessing; they are not measured latency or hardware FLOP counts.

### Parameter calculation

A fully connected layer with n input units and m output units contains n × m weights and m biases:

```math
P_{\text{linear}}=(n+1)m
```

| Model | Layer | Parameters |
| --- | --- | ---: |
| Baseline | 784 → 128 | 100,480 |
| Baseline | 128 → 64 | 8,256 |
| Baseline | 64 → 10 | 650 |
| Deeper | 784 → 256 | 200,960 |
| Deeper | 256 → 128 | 32,896 |
| Deeper | 128 → 64 | 8,256 |
| Deeper | 64 → 32 | 2,080 |
| Deeper | 32 → 10 | 330 |

ReLU and flattening introduce no trainable parameters. The final linear layer produces raw logits, as expected by cross-entropy loss.

## Dataset and preprocessing

Fashion-MNIST is a standard 10-class benchmark consisting of 28 × 28 grayscale clothing images, with 60,000 training examples and 10,000 test examples in its standard split. The implementation loads the split through `torchvision.datasets.FashionMNIST` and stores downloaded data under `./data`.

| Class ID | Label | Class ID | Label |
| ---: | --- | ---: | --- |
| 0 | T-shirt/top | 5 | Sandal |
| 1 | Trouser | 6 | Shirt |
| 2 | Pullover | 7 | Sneaker |
| 3 | Dress | 8 | Bag |
| 4 | Coat | 9 | Ankle Boot |

Images are converted to tensors and normalized using the constants in the source:

```math
x_{\text{normalized}}=\frac{x-0.1307}{0.3081}
```

These are commonly used MNIST normalization constants; the source does not establish that they were estimated from Fashion-MNIST. Computing the training split's own statistics is a reasonable future experiment.

| Data-loader setting | Training | Test |
| --- | --- | --- |
| Batch size | 64 | 64 |
| Shuffle | Yes | No |
| Expected batches per standard split | 938 | 157 |

The final partial batch is retained. Both splits receive the same transformation; there is no explicit augmentation, validation split or class rebalancing.

## Training pipeline

```mermaid
flowchart TD
    A["Fashion-MNIST training split"] --> B["Tensor conversion and normalization"]
    B --> C["Shuffled mini-batches of 64"]
    C --> D["Clear previous gradients"]
    D --> E["Forward pass through MLP"]
    E --> F["10 raw class logits"]
    F --> G["Cross-entropy loss"]
    G --> H["Backpropagate gradients"]
    H --> I["SGD + momentum update"]
    I --> J["Accumulate loss and correct predictions"]
    J --> K{"More batches?"}
    K -->|Yes| D
    K -->|No| L["Print epoch loss and accuracy"]
    L --> M{"More epochs?"}
    M -->|Yes| C
    M -->|No| N["Training complete"]
```

### Training configuration

| Hyperparameter | Value |
| --- | --- |
| Optimizer | Stochastic gradient descent |
| Learning rate | 0.001 |
| Momentum | 0.9 |
| Batch size | 64 |
| Epoch count | Supplied by the caller as T |
| Intended loss | Cross-entropy, supplied by the caller |
| Weight initialization | PyTorch Linear defaults |
| Device handling | No explicit CPU/GPU transfer in the source |

### Forward pass and activation

Each hidden layer applies an affine transformation followed by ReLU:

```math
a^{(l)}=\operatorname{ReLU}(W^{(l)}a^{(l-1)}+b^{(l)}),
\qquad \operatorname{ReLU}(x)=\max(0,x)
```

The final layer emits logits z for the ten classes. Cross-entropy for a single example with target class y is:

```math
\mathcal{L}(z,y)=-z_y+\log\left(\sum_{j=0}^{9}e^{z_j}\right)
```

PyTorch's `nn.CrossEntropyLoss()` operates on logits directly; an explicit softmax is not needed during training.

### Backpropagation and optimization

The training loop clears accumulated gradients, computes predictions and loss, calls `loss.backward()` and updates the parameters through `optimizer.step()`.

For standard SGD with momentum as configured here, the update can be expressed as:

```math
v_t=0.9v_{t-1}+\nabla_\theta\mathcal{L}_t,
\qquad \theta_t=\theta_{t-1}-0.001v_t
```

The source aggregates the mean batch loss weighted by its sample count, so the final short batch does not receive disproportionate weight. Training accuracy is based on the predictions made during each batch's forward pass, while parameters change across the epoch.

## Evaluation and inference

```mermaid
flowchart LR
    A["Test images"] --> B["model.eval() + no_grad()"]
    B --> C["Raw logits"]
    C --> D["Cross-entropy and argmax"]
    D --> E["Average test loss and accuracy"]
    C --> F["Softmax for single-image prediction"]
    F --> G["Top 3 class probabilities"]
```

The evaluation function uses the test loader, disables gradient tracking and calculates sample-weighted mean loss and classification accuracy:

```math
\text{Accuracy}=\frac{\text{correct predictions}}{\text{total examples}}\times100\%
```

For individual images, `predict_label()` adds a batch dimension, applies softmax and selects the three highest-probability classes with `torch.topk()`:

```math
p_k=\frac{e^{z_k}}{\sum_{j=0}^{9}e^{z_j}}
```

Top-three results are printed in descending probability order with their clothing labels. These probabilities are model outputs, not calibrated guarantees of correctness. The code does not calculate aggregate top-three accuracy.

## Verified implementation checks

An independent PyTorch CPU smoke test recreated the exact layer configurations and optimizer settings using a synthetic batch of 64 images with shape (64, 1, 28, 28), synthetic labels and seed 42. Both models were checked for forward-pass dimensions, finite gradients, parameter updates, probability normalization and top-k output.

| Check | Baseline | Deeper |
| --- | --- | --- |
| Trainable parameter count | 109,386 | 244,522 |
| Forward output shape | (64, 10) | (64, 10) |
| Finite gradients | Pass | Pass |
| Parameters updated by SGD | Pass | Pass |
| Softmax sum approximately 1 | Pass | Pass |
| Single-image top-three output shape | (1, 3) | (1, 3) |
| Synthetic batch loss before one update | 2.316090 | 2.310519 |
| Synthetic batch loss after one update | 2.315686 | 2.310507 |

Environment: PyTorch 2.10.0 CPU, torchvision 0.25.0 CPU. These results establish that the reproduced architectures and training operations are mechanically functional, not that either model has learned Fashion-MNIST. The original Python module was inspected, not directly executed in this smoke test.

**Dataset performance is not yet verified:** the dataset was absent locally and its download failed due to network name-resolution restrictions. Accordingly, no Fashion-MNIST test accuracy, training curve, confusion matrix or claim that the deeper model performs better is presented.

## Reproduce a training comparison

Install a compatible Python 3 environment with PyTorch and torchvision. The first dataset load requires internet access.

```bash
git clone https://github.com/sagoyal22/Neural-Network-.git
cd Neural-Network-
python -m pip install torch torchvision
```

The source defines functions but does not automatically train when executed. Use the following example in a separate script or Python session from the repository root:

```python
import torch
from torch import nn
from model import (
    get_data_loader,
    build_model,
    build_deeper_model,
    train_model,
    evaluate_model,
    predict_label,
)

criterion = nn.CrossEntropyLoss()
test_loader = get_data_loader(training=False)

for name, builder in [
    ("Baseline", build_model),
    ("Deeper", build_deeper_model),
]:
    torch.manual_seed(42)
    network = builder()

    # Reset the seed before constructing / iterating the training loader
    # so both comparisons use the same shuffled batch sequence.
    torch.manual_seed(123)
    train_loader = get_data_loader(training=True)

    print(name)
    train_model(network, train_loader, criterion, T=5)
    evaluate_model(network, test_loader, criterion)

    images, labels = next(iter(test_loader))
    predict_label(network, images, index=0)
```

Five epochs and the random seeds are example experimental settings, not defaults defined by the repository. Record the printed epoch metrics for each model and plot loss and accuracy against epoch number to compare convergence. Repeat with multiple seeds before drawing conclusions.

## Implementation map

| Function | Responsibility |
| --- | --- |
| `get_data_loader(training=True)` | Download and preprocess the selected dataset split |
| `build_model()` | Construct the baseline MLP |
| `build_deeper_model()` | Construct the deeper MLP |
| `train_model(model, train_loader, criterion, T)` | Train using SGD and report per-epoch metrics |
| `evaluate_model(model, test_loader, criterion, show_loss=True)` | Calculate held-out loss and accuracy |
| `predict_label(model, test_images, index)` | Print the three most probable class labels |

## Repository structure

```text
Neural-Network-/
├── model.py                    Data loading, models, training and inference
├── docs/
│   └── model-architectures.svg Architecture and parameter visualization
└── README.md
```

## Limitations and future experiments

- Measure both architectures on Fashion-MNIST using a controlled training budget and repeated seeds.
- Add a separate validation split for hyperparameter selection, reserving the test set for final evaluation.
- Return structured training histories instead of only printing metrics, and create genuine learning curves.
- Compute Fashion-MNIST-specific normalization statistics and compare their effect.
- Add confusion matrices, per-class metrics, checkpointing and automated tests.
- Compare against a convolutional network that explicitly uses local spatial features.
- Larger model capacity alone does not establish improved accuracy or generalization.

## Skills demonstrated

PyTorch · Neural networks · Supervised learning · Image classification · Backpropagation · SGD with momentum · Model evaluation · Parameter and complexity analysis · Python

Developed by [Saniya Goyal](https://github.com/sagoyal22).
