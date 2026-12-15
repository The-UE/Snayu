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

## Features

- **Pure NumPy core** — readable, explicit forward and backward passes running on CPU.
- **Flat top-level API** — import every layer, activation, loss, and utility directly from `snayu`.
- **Modular layer composition** — assemble networks as standard Python lists of `Layer` instances.
- **Built-in activations & losses** — `Sigmoid`, `ReLU`, `LeakyReLU`, `Tanh`, `SoftmaxLayer`, `MSE`, `MAE`, `BinaryCrossEntropy`, and `CategoricalCrossEntropy`.
- **Inverted dropout regularization** — `DropoutLayer` is automatically enabled during `train()` and disabled afterward for inference.
- **Training curves out of the box** — `train()` tracks per-epoch loss and accuracy and plots dual-axis training history with Matplotlib.
- **Safe `.npz` model persistence** — `save_model()` and `load_model()` store versioned architecture metadata and weights in a single compressed `.npz` file loaded with `allow_pickle=False`.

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

## Quickstart

Train a small network on XOR, save it to disk, reload it, and run inference:

```python
import numpy as np
from snayu import (
    DenseLayer,
    Sigmoid,
    MSE,
    train,
    predict,
    save_model,
    load_model,
)

np.random.seed(42)

# Dataset: 4 samples stored as column vectors -> X: (4, 2, 1), Y: (4, 1, 1)
X = np.reshape([[0, 0], [0, 1], [1, 0], [1, 1]], (4, 2, 1))
Y = np.reshape([0, 1, 1, 0], (4, 1, 1))

# Define architecture
network = [
    DenseLayer(2, 3),
    Sigmoid(),
    DenseLayer(3, 1),
    Sigmoid(),
]

# Train with sample-by-sample SGD
history = train(
    network,
    MSE(),
    X,
    Y,
    epochs=3000,
    learning_rate=0.1,
    verbose=False,
    plot=True,
)

# Save and reload
model_path = save_model(network, "saved_models/xor_model.npz")
loaded_network = load_model(model_path)

# Run inference
for x, y in zip(X, Y):
    y_pred = predict(loaded_network, x)
    print(f"{x.ravel().tolist()} -> {y_pred.item():.4f} (target: {y.item()})")
```

## API Reference

All public classes and functions are re-exported at the package root (`from snayu import ...`) as well as from their submodules (`snayu.layer`, `snayu.functions`, `snayu.network`). The installed package version is available via `snayu.__version__`.

### Layers (`snayu.layer`)

| Class | Signature | Description |
|---|---|---|
| `Layer` | `Layer` | Abstract base class defining `forward(inputs)` and `backward(grad_output, learning_rate)` |
| `DenseLayer` | `DenseLayer(input_size, output_size)` | Fully connected layer (`Z = W @ X + b`) with `1 / sqrt(input_size)` normal weight init, zero biases, and in-place SGD updates |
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
| `train` | `train(network, loss_layer, x_train, y_train, epochs=10, learning_rate=0.01, verbose=True, plot=True)` | Runs sample-by-sample SGD, toggles `training` mode on dropout layers, optionally plots curves, and returns `{"loss": [...], "accuracy": [...]}` |
| `predict` | `predict(network, inputs)` | Runs a sequential forward pass through every layer in `network` |
| `save_model` | `save_model(network, filepath)` | Saves versioned architecture metadata and `DenseLayer` weights/biases to a compressed `.npz` file and returns the saved path |
| `load_model` | `load_model(filepath, custom_layers=None)` | Safely loads a `.npz` model (`allow_pickle=False`), validates tensor shapes, and returns the reconstructed layer list |
| `plot_history` | `plot_history(history, log_loss=False, save_path=None)` | Renders a dark-themed dual-axis loss & accuracy chart (with optional log-scale loss and 300 DPI PNG export) |

## Data Conventions & Patterns

Snayu represents individual samples as **column vectors**:

- **Single input**: shape `(features, 1)`
- **Single target**: shape `(outputs, 1)`
- **Training set**: `x_train` of shape `(N, features, 1)` and `y_train` of shape `(N, outputs, 1)`
- **Vectorized inference**: `predict(network, X_cols)` also works on a `(features, N)` matrix of `N` column vectors stacked side by side

### Multi-Class Classification with Dropout

Finish the network with `SoftmaxLayer()`, pair it with `CategoricalCrossEntropy()`, and encode targets as one-hot column vectors of shape `(num_classes, 1)`:

```python
from snayu import (
    DenseLayer,
    ReLU,
    DropoutLayer,
    SoftmaxLayer,
    CategoricalCrossEntropy,
    train,
)

network = [
    DenseLayer(input_size=16, output_size=32),
    ReLU(),
    DropoutLayer(rate=0.3),
    DenseLayer(input_size=32, output_size=3),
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

- `train()` automatically sets `layer.training = True` before training and `layer.training = False` afterward.
- Epoch accuracy uses a `0.5` threshold for single-output models and `argmax` for multi-output models. For regression tasks (linear output + `MSE` / `MAE`), monitor `history["loss"]`.

## Model Persistence

`save_model(network, filepath)` automatically appends `.npz` if omitted, creates parent directories as needed, and writes a single compressed archive containing:

- `__architecture__` — JSON metadata (`version: 1`) storing layer order, types, and hyperparameters (`input_nodes`, `output_nodes`, `rate`, `alpha`).
- `layer_{idx}_weights` and `layer_{idx}_biases` — NumPy arrays for each `DenseLayer`.

`load_model(filepath, custom_layers=None)` reads the archive with `allow_pickle=False`, checks format version and weight/bias shapes, initializes any `DropoutLayer` in inference mode (`training=False`), and returns the rebuilt layer list.

Supported layers for serialization include all built-in layers (`DenseLayer`, `DropoutLayer`, `SoftmaxLayer`, `Sigmoid`, `ReLU`, `LeakyReLU`, `Tanh`) plus named subclasses of `ActivationLayer`:

```python
loaded_network = load_model(
    "saved_models/model.npz",
    custom_layers={"Softplus": Softplus},
)
```

## Extending Snayu

### Custom Activation

Subclass `ActivationLayer` and pass the forward function and its derivative to `super().__init__()`:

```python
import numpy as np
from snayu import ActivationLayer


class Softplus(ActivationLayer):
    def __init__(self):
        def softplus(x):
            return np.log1p(np.exp(x))

        def softplus_prime(x):
            return 1.0 / (1.0 + np.exp(-x))

        super().__init__(softplus, softplus_prime)
```

### Custom Loss or Layer

- **Custom loss**: subclass `LossLayer` and pass `(loss_func, loss_func_prime)` to `super().__init__()`.
- **Custom layer**: subclass `Layer` and implement `forward(self, inputs)` and `backward(self, grad_output, learning_rate)`.

## Examples

The repository includes runnable Jupyter notebooks under `Examples/`:

- [`Examples/xor.ipynb`](https://github.com/The-UE/Snayu/blob/main/Examples/xor.ipynb) — end-to-end walkthrough of setup, training, saving, inspecting `.npz` metadata, and reloading on XOR.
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
│   └── universal_approximator.ipynb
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
