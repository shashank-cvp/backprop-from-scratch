# Backprop from Scratch

Building a minimal autograd engine and neural network library from scratch — understanding automatic differentiation, backpropagation, and optimization at the lowest level.

Inspired by Andrej Karpathy's micrograd, but built independently from first principles.

---

## What's Inside

| Component | Description |
|---|---|
| `autograd/` | Scalar-valued autograd engine with forward + backward pass |
| `nn/` | Neural network layers built on top of autograd |
| `optim/` | SGD, Adam optimizers from scratch |
| `notebooks/` | Math walkthroughs and training demos |

---

## Structure

```
backprop-from-scratch/
├── autograd/
│   ├── engine.py        # Value class with __add__, __mul__, backward()
│   └── __init__.py
├── nn/
│   ├── layers.py        # Linear, ReLU, Sigmoid
│   ├── loss.py          # MSE, Cross Entropy
│   └── __init__.py
├── optim/
│   ├── sgd.py
│   ├── adam.py
│   └── __init__.py
├── notebooks/
│   ├── 01_autograd_basics.ipynb       # Chain rule, computation graph
│   ├── 02_building_nn.ipynb           # MLP from scratch
│   ├── 03_training_mnist.ipynb        # Train on MNIST, CPU only
│   └── 04_comparing_pytorch.ipynb     # Side by side with PyTorch
├── tests/
│   └── test_autograd.py
├── requirements.txt
└── README.md
```

---

## Key Concepts Covered

- Computation graphs and dynamic tracing
- Chain rule and gradient accumulation
- Forward and backward pass implementation
- Numerical gradient checking
- SGD and Adam from scratch
- Training an MLP on MNIST (CPU only, no GPU needed)

---

## Setup

```bash
git clone https://github.com/shashank-cvp/backprop-from-scratch
cd backprop-from-scratch
pip install -r requirements.txt
```

---

## Requirements

```
numpy
matplotlib
torch  # only for validation comparison
jupyter
```
