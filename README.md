<p align="center">
  <img src="https://raw.githubusercontent.com/The-UE/Snayu/main/assets/snayu-banner.png" alt="Snayu" width="720">
</p>

<p align="center">
  <strong>A lightweight neural network library built from scratch in pure NumPy.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/NumPy-Core-013243?logo=numpy&logoColor=white" alt="NumPy">
  <a href="https://github.com/The-UE/Snayu/blob/main/LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-2EA44F" alt="MIT License">
  </a>
  <a href="https://www.youtube.com/@TheUnemployedEng">
    <img src="https://img.shields.io/badge/YouTube-Video%20Series-FF0000?logo=youtube&logoColor=white" alt="Snayu Video Series on YouTube">
  </a>
</p>

---

**Snayu** (*"nerve"* in Bengali) is an educational Python package that implements feedforward neural networks from first principles using NumPy. Every forward pass, analytical derivative, backpropagation step, and SGD update is written explicitly without autograd engines or heavy ML frameworks.

<p align="center">
  <img src="assets/universal_approximator.gif" alt="Universal function approximation trained with Snayu" width="800">
  <br>
  <em>A <code>2 → 64 → 64 → 32 → 1</code> Tanh network learning a 2D surface in <a href="https://github.com/The-UE/Snayu/blob/main/Examples/universal_approximator.ipynb">Examples/universal_approximator.ipynb</a>.</em>
</p>

## ✨ Key Features

| Feature | What Snayu Provides |
|---|---|
| **Pure NumPy Core** | Transparent, explicit implementations of every forward pass, analytical derivative, and SGD update—no autograd black boxes. |
| **Flat, Clean API** | Import everything directly from `snayu` (`from snayu import DenseLayer, ReLU, train, ...`) and compose networks as plain Python lists. |
| **Built-in Layers** | `DenseLayer` (scaled normal init), `ActivationLayer`, inverted `DropoutLayer`, numerically stable `SoftmaxLayer`, and `LossLayer`. |
| **Activations & Losses** | `Sigmoid`, `ReLU`, `LeakyReLU`, `Tanh` paired with `MSE`, `MAE`, `BinaryCrossEntropy`, and `CategoricalCrossEntropy`. |
| **Automatic Dropout Mode** | `train()` automatically turns `DropoutLayer` **on** during training and **off** for inference; loaded models default to inference mode. |
| **Built-in Training Plots** | `train()` logs per-epoch loss & accuracy and renders a dark-themed dual-axis Matplotlib chart (`plot_history()` also supports log scale & 300 DPI export). |
| **Safe `.npz` Persistence** | `save_model()` and `load_model()` bundle versioned JSON architecture metadata and NumPy weights into one compressed `.npz` file loaded with `allow_pickle=False`. |
| **Easy to Extend** | Write custom activations, losses, or layers by subclassing `ActivationLayer`, `LossLayer`, or `Layer` in just a few lines. |

## Installation

Snayu requires **Python 3.9+** and depends only on `numpy` and `matplotlib`.

```bash
pip install snayu
```

Or install from source in editable mode:

```bash
git clone https://github.com/The-UE/Snayu.git
cd Snayu
pip install -e .
```

## 🚀 How to Use

Using Snayu follows five simple steps: **format data → stack layers → train → predict → save & load**.

### 1. Format Your Data as Column Vectors

Snayu expects each sample to be a **column vector**:

| Tensor | Shape | Example |
|---|---|---|
| Single input sample | `(features, 1)` | `(2, 1)` for 2 input features |
| Single target sample | `(outputs, 1)` | `(1, 1)` for binary/regression, `(num_classes, 1)` one-hot for multi-class |
| Training dataset (`x_train`, `y_train`) | `(N, features, 1)` and `(N, outputs, 1)` | `(100, 2, 1)` and `(100, 1, 1)` |
| Vectorized inference (`predict` only) | `(features, N)` | `(2, 100)` — `N` column vectors side by side |

```python
import numpy as np

# 4 XOR samples -> X: (4, 2, 1), Y: (4, 1, 1)
X = np.reshape([[0, 0], [0, 1], [1, 0], [1, 1]], (4, 2, 1))
Y = np.reshape([0, 1, 1, 0], (4, 1, 1))
```

### 2. Define the Network

Build a network as a standard Python list of layers:

```python
from snayu import DenseLayer, Sigmoid

np.random.seed(42)  # reproducible weight initialization

network = [
    DenseLayer(2, 3),
    Sigmoid(),
    DenseLayer(3, 1),
    Sigmoid(),
]
```

### 3. Train & Visualize History

Pass your `network`, a loss instance, training data, and hyperparameters to `train()`:

```python
from snayu import MSE, train, plot_history

history = train(
    network,
    MSE(),
    X,
    Y,
    epochs=3000,
    learning_rate=0.1,
    verbose=False,   # set True to print loss & accuracy each epoch
    plot=True,       # set False in headless environments
)

# Optional: re-plot with log-scale loss and save a 300 DPI PNG
plot_history(history, log_loss=True, save_path="training_curve.png")
```

`train()` returns `{"loss": [...], "accuracy": [...]}`. Accuracy uses a `0.5` threshold for single-output networks and `argmax` for multi-output networks.

### 4. Run Predictions

Predict on a single column vector `(features, 1)`—or pass a `(features, N)` matrix to evaluate many samples at once:

```python
from snayu import predict

# Single-sample inference
for x, y in zip(X, Y):
    y_pred = predict(network, x)
    print(f"{x.ravel().tolist()} -> {y_pred.item():.4f} (target: {y.item()})")

# Vectorized inference across all 4 samples at once: shape (2, 4) -> (1, 4)
X_cols = np.array([[0, 0, 1, 1], [0, 1, 0, 1]])
preds = predict(network, X_cols)
```

### 5. Save & Reload Models

Persist architecture metadata and trained weights to a single `.npz` file (`.npz` is appended automatically if omitted, and parent folders are created for you):

```python
from snayu import save_model, load_model

model_path = save_model(network, "saved_models/xor_model.npz")
loaded_network = load_model(model_path)

# Loaded model is ready for inference (with DropoutLayer.training = False)
y_pred = predict(loaded_network, X[1])
```

---

### Common Task Recipes

#### Multi-Class Classification (with Dropout)

End with `SoftmaxLayer()`, train with `CategoricalCrossEntropy()`, and pass one-hot targets of shape `(N, num_classes, 1)`:

```python
from snayu import (
    DenseLayer,
    ReLU,
    DropoutLayer,
    SoftmaxLayer,
    CategoricalCrossEntropy
)

network = [
    DenseLayer(16, 32),
    ReLU(),
    DropoutLayer(rate=0.3),  # automatically on during train(), off afterward
    DenseLayer(32, 3),
    SoftmaxLayer(),
]

history = train(
    network,
    CategoricalCrossEntropy(),
    x_train,  # shape: (N, 16, 1)
    y_train,  # one-hot shape: (N, 3, 1)
    epochs=50,
    learning_rate=0.01,
    plot=False,
)
```

#### Regression (Continuous Targets)

Omit the final activation so the output layer is linear, and pair with `MSE()` or `MAE()`:

```python
from snayu import DenseLayer, Tanh, MSE, train

network = [
    DenseLayer(2, 64),
    Tanh(),
    DenseLayer(64, 32),
    Tanh(),
    DenseLayer(32, 1),  # linear output for unbounded real targets
]

history = train(network, MSE(), x_train, y_train, epochs=200, learning_rate=0.001, plot=False)
```

## Extending Snayu

### Custom Activation (with Save/Load Support)

Subclass `ActivationLayer` and pass the activation function and its derivative to `super().__init__()`:

```python
import numpy as np
from snayu import ActivationLayer, DenseLayer, save_model, load_model


class Softplus(ActivationLayer):
    def __init__(self):
        def softplus(x):
            return np.log1p(np.exp(x))

        def softplus_prime(x):
            return 1.0 / (1.0 + np.exp(-x))

        super().__init__(softplus, softplus_prime)


network = [DenseLayer(2, 4), Softplus(), DenseLayer(4, 1)]
save_model(network, "saved_models/softplus_model.npz")

# Register custom ActivationLayer subclasses when loading
loaded_network = load_model(
    "saved_models/softplus_model.npz",
    custom_layers={"Softplus": Softplus},
)
```

### Custom Loss or Layer

- **Custom loss**: subclass `LossLayer` and pass `(loss_func, loss_func_prime)` to `super().__init__()`.
- **Custom layer**: subclass `Layer` and implement `forward(self, inputs)` and `backward(self, grad_output, learning_rate)`.

## API Reference

All public symbols are re-exported at the package root (`from snayu import ...`) as well as from their submodules (`snayu.layer`, `snayu.functions`, `snayu.network`). Check the installed version with `snayu.__version__`.

### Layers (`snayu.layer`)

| Class | Signature | Description |
|---|---|---|
| `Layer` | `Layer` | Abstract base class defining `forward(inputs)` and `backward(grad_output, learning_rate)` |
| `DenseLayer` | `DenseLayer(input_size, output_size)` | Fully connected layer (`Z = W @ X + b`) with `1 / sqrt(input_size)` normal weight init, zero biases, and SGD updates |
| `ActivationLayer` | `ActivationLayer(activation_func, activation_func_prime)` | Wraps an element-wise activation function and its derivative |
| `DropoutLayer` | `DropoutLayer(rate=0.5)` | Inverted dropout (`rate` in `[0, 1)`); active only when `training=True` |
| `SoftmaxLayer` | `SoftmaxLayer()` | Numerically stable softmax along `axis=0` with exact Jacobian-vector product backward pass |
| `LossLayer` | `LossLayer(loss_func, loss_func_prime)` | Wraps a loss function and its derivative (`forward(y_pred, y_true)` and `backward(y_pred, y_true)`) with input validation |

### Activations & Losses (`snayu.functions`)

| Category | Classes | Submodule |
|---|---|---|
| Activations | `Sigmoid()`, `ReLU()`, `LeakyReLU(alpha=0.01)`, `Tanh()` | `snayu.functions.ActivationFunctions` |
| Losses | `MSE()`, `MAE()`, `BinaryCrossEntropy(eps=1e-12)`, `CategoricalCrossEntropy(eps=1e-12)` | `snayu.functions.LossFunctions` |

### Network Utilities (`snayu.network`)

| Function | Signature | Description |
|---|---|---|
| `train` | `train(network, loss_layer, x_train, y_train, epochs=10, learning_rate=0.01, verbose=True, plot=True)` | Runs sample-by-sample SGD, toggles dropout `training` mode, optionally plots curves, and returns `{"loss": [...], "accuracy": [...]}` |
| `predict` | `predict(network, inputs)` | Runs a sequential forward pass through every layer in `network` |
| `save_model` | `save_model(network, filepath)` | Saves versioned JSON architecture metadata and `DenseLayer` weights/biases to a compressed `.npz` file and returns the saved path |
| `load_model` | `load_model(filepath, custom_layers=None)` | Safely loads a `.npz` model (`allow_pickle=False`), validates tensor shapes, and returns the reconstructed layer list |
| `plot_history` | `plot_history(history, log_loss=False, save_path=None)` | Renders a dark-themed dual-axis loss & accuracy chart (with optional log-scale loss and 300 DPI PNG export) |

## Examples

Runnable Jupyter notebooks are available under `Examples/`:

- [`Examples/xor.ipynb`](https://github.com/The-UE/Snayu/blob/main/Examples/xor.ipynb) — end-to-end walkthrough of setup, training, saving, inspecting `.npz` metadata, and reloading on XOR.
- [`Examples/fashion_mnist.ipynb`](https://github.com/The-UE/Snayu/blob/main/Examples/fashion_mnist.ipynb) — 10-class image classification on Fashion-MNIST with a `784 → 128 → 64 → 10` `ReLU` + `DropoutLayer` + `SoftmaxLayer` network trained with `CategoricalCrossEntropy`, including vectorized test evaluation, prediction visualizations, and `.npz` save/reload verification.
- [`Examples/universal_approximator.ipynb`](https://github.com/The-UE/Snayu/blob/main/Examples/universal_approximator.ipynb) — training a 3-hidden-layer `Tanh` network to approximate a 2D surface and rendering the training animation.

## Package Layout

```text
Snayu/
├── pyproject.toml
├── LICENSE
├── README.md
├── src/
│   └── snayu/
│       ├── __init__.py                      # Top-level public API & __version__
│       ├── layer/
│       │   ├── __init__.py
│       │   ├── BaseLayer.py                 # Abstract Layer interface
│       │   ├── DenseLayer.py                # Fully connected layer with SGD update
│       │   ├── ActivationLayer.py           # Element-wise activation wrapper
│       │   ├── DropoutLayer.py              # Inverted dropout regularization
│       │   ├── SoftmaxLayer.py              # Softmax + Jacobian-vector backward
│       │   └── LossLayer.py                 # Loss wrapper base class
│       ├── functions/
│       │   ├── __init__.py
│       │   ├── ActivationFunctions.py       # Sigmoid, ReLU, LeakyReLU, Tanh
│       │   └── LossFunctions.py             # MSE, MAE, BinaryCrossEntropy, CategoricalCrossEntropy
│       └── network/
│           ├── __init__.py
│           ├── train.py                     # Sample-by-sample SGD training loop
│           ├── predict.py                   # Forward inference pass
│           ├── save.py                      # Compressed .npz serialization
│           ├── load.py                      # Safe .npz deserialization
│           └── utils.py                     # Accuracy helper & Matplotlib plotting
├── Examples/
│   ├── xor.ipynb
│   ├── fashion_mnist.ipynb
│   └── universal_approximator.ipynb
├── saved_models/
│   └── fashion_mnist_model.npz
└── assets/
    ├── snayu-banner.png
    ├── snayu-poster.png
    └── universal_approximator.gif
```

## ⚠️ Limitations

> ⚠️ **Snayu is built for learning and readability, not production throughput:**
>
> - <span style="color:#E53935"><strong>CPU-only pure NumPy execution — no GPU backend, autograd engine, or compiled kernels.</strong></span>
> - <span style="color:#E53935"><strong>Single-sample SGD only — no mini-batch training loop, momentum, or adaptive optimizers (e.g. Adam).</strong></span>
> - <span style="color:#E53935"><strong>Feedforward dense architectures only — no convolutional, recurrent, normalization, or attention layers.</strong></span>
> - <span style="color:#E53935"><strong>Serialization covers built-in layers and named <code>ActivationLayer</code> subclasses only (custom <code>Layer</code> subclasses are not serialized automatically).</strong></span>
> - <span style="color:#E53935"><strong>Headless environments require <code>plot=False</code> in <code>train()</code> to avoid opening a Matplotlib GUI window; call <code>np.random.seed(...)</code> before creating layers for reproducible runs.</strong></span>

## License & Contributing

Released under the [MIT License](https://github.com/The-UE/Snayu/blob/main/LICENSE).

Issues and pull requests are welcome at [github.com/The-UE/Snayu](https://github.com/The-UE/Snayu). Please keep contributions minimal, easy to read, and free of extra dependencies beyond NumPy and Matplotlib.

For video walkthroughs of the implementation from scratch, check out the [Snayu YouTube series](https://www.youtube.com/@TheUnemployedEng).
