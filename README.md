<p align="center">
  <img src="assets/snayu-banner.png" alt="Snayu" width="720">
</p>

<p align="center">
  <strong>A lightweight neural network library built from scratch in pure NumPy.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/NumPy-Core-013243?logo=numpy&logoColor=white" alt="NumPy">
  <a href="https://www.youtube.com/@TheUnemployedEng">
    <img src="https://img.shields.io/badge/YouTube-Video%20Series-FF0000?logo=youtube&logoColor=white" alt="Snayu Video Series on YouTube">
  </a>
</p>

---

**Snayu** (*"nerve"* in Bengali) implements feedforward neural networks from first principles using NumPy. Every forward pass, analytical derivative, gradient propagation step, and SGD update is written explicitly without autograd engines or external ML frameworks.

<p align="center">
  <img src="Examples/universal_approximator.gif" alt="Universal function approximation trained with Snayu" width="800">
  <br>
  <em>A <code>2 → 64 → 64 → 32 → 1</code> Tanh network learning a 2D surface in <a href="Examples/universal_approximator.ipynb">Examples/universal_approximator.ipynb</a>.</em>
</p>

## Features

- **Pure NumPy core** — transparent, readable implementations of every forward and backward pass.
- **Modular layer API** — compose networks as standard Python lists of `Layer` objects.
- **Built-in activations & losses** — `Sigmoid`, `ReLU`, `LeakyReLU`, `Tanh`, `SoftmaxLayer`, `MSE`, `MAE`, `BinaryCrossEntropy`, and `CategoricalCrossEntropy`.
- **Regularization** — inverted `DropoutLayer` automatically toggled between training and inference.
- **Training & visualization** — `train()` tracks per-epoch loss/accuracy and plots training curves via Matplotlib.
- **Safe model persistence** — `save_model()` and `load_model()` store architecture metadata and weights in a single compressed `.npz` file loaded with `allow_pickle=False`.

## Installation

Snayu requires **Python 3.9+** (developed on Python 3.11).

```bash
git clone https://github.com/TheUnemployedEngineer/Snayu.git
cd Snayu

python -m venv .env
.env\Scripts\activate          # Windows
# source .env/bin/activate     # macOS / Linux

pip install numpy matplotlib
pip install jupyter pillow     # optional: for running the notebook examples
```

## Quickstart

```python
import numpy as np
from Layer.DenseLayer import DenseLayer
from Functions.ActivationFunctions import Sigmoid
from Functions.LossFunctions import MSE
from Network.train import train
from Network.predict import predict
from Network.save import save_model
from Network.load import load_model

np.random.seed(42)

# XOR dataset: column vectors -> X: (4, 2, 1), Y: (4, 1, 1)
X = np.reshape([[0, 0], [0, 1], [1, 0], [1, 1]], (4, 2, 1))
Y = np.reshape([0, 1, 1, 0], (4, 1, 1))

# Define architecture
network = [
    DenseLayer(2, 3),
    Sigmoid(),
    DenseLayer(3, 1),
    Sigmoid(),
]

# Train
history = train(network, MSE(), X, Y, epochs=3000, learning_rate=0.1, verbose=False, plot=True)

# Save & reload
save_model(network, "saved_models/xor_model.npz")
loaded_network = load_model("saved_models/xor_model.npz")

# Inference
for x, y in zip(X, Y):
    y_pred = predict(loaded_network, x)
    print(f"{x.ravel().tolist()} -> {y_pred.item():.4f} (target: {y.item()})")
```

To run this interactively step by step, open [`Examples/xor.ipynb`](Examples/xor.ipynb):

```bash
jupyter notebook Examples/xor.ipynb
```

## API Reference

### Layers (`Layer`)

| Class | Signature | Description |
|---|---|---|
| `Layer` | `Layer.BaseLayer.Layer` | Abstract base class defining `forward(inputs)` and `backward(grad_output, learning_rate)` |
| `DenseLayer` | `DenseLayer(input_size, output_size)` | Fully connected layer ($Z = WX + b$) with Xavier-scaled normal init and SGD parameter updates |
| `ActivationLayer` | `ActivationLayer(activation_func, activation_func_prime)` | Applies an element-wise activation function and its derivative |
| `DropoutLayer` | `DropoutLayer(rate=0.5)` | Inverted dropout; active only when `training=True` |
| `SoftmaxLayer` | `SoftmaxLayer()` | Numerically stable softmax with Jacobian-vector product backward pass |
| `LossLayer` | `LossLayer(loss_func, loss_func_prime)` | Wraps a loss function and its derivative with input validation |

### Activations & Losses (`Functions`)

| Module | Available Classes |
|---|---|
| `Functions.ActivationFunctions` | `Sigmoid()`, `ReLU()`, `LeakyReLU(alpha=0.01)`, `Tanh()` |
| `Functions.LossFunctions` | `MSE()`, `MAE()`, `BinaryCrossEntropy(eps=1e-12)`, `CategoricalCrossEntropy(eps=1e-12)` |

### Network Utilities (`Network`)

| Function | Signature | Description |
|---|---|---|
| `train` | `train(network, loss_layer, x_train, y_train, epochs=10, learning_rate=0.01, verbose=True, plot=True)` | Runs sample-by-sample SGD and returns `{"loss": [...], "accuracy": [...]}` |
| `predict` | `predict(network, inputs)` | Runs a forward pass through all layers in `network` |
| `save_model` | `save_model(network, filepath)` | Saves network layout and `DenseLayer` weights/biases to a compressed `.npz` file |
| `load_model` | `load_model(filepath, custom_layers=None)` | Reconstructs a saved `.npz` model into a layer list ready for inference or further training |
| `plot_history` | `plot_history(history, log_loss=False, save_path=None)` | Plots dual-axis loss and accuracy curves from `train()` history |

## Data Conventions

Snayu represents individual samples as **column vectors**:

- **Input sample**: shape `(features, 1)`
- **Target sample**: shape `(outputs, 1)`
- **Training set**: `x_train` of shape `(N, features, 1)`, `y_train` of shape `(N, outputs, 1)`

For **multi-class classification**, finish the network with `SoftmaxLayer()`, use `CategoricalCrossEntropy()`, and encode targets as one-hot vectors of shape `(num_classes, 1)`.

For **regularization**, insert `DropoutLayer(rate=0.3)` between layers. `train()` enables dropout during training and disables it afterward; models loaded via `load_model()` default to evaluation mode (`training=False`).

## Model Persistence

`save_model()` stores the network in a single compressed `.npz` archive containing:

- `__architecture__` — versioned JSON blueprint describing layer types, order, and parameters (`input_size`, `output_size`, `rate`, `alpha`).
- `layer_{idx}_weights` / `layer_{idx}_biases` — binary NumPy arrays for each `DenseLayer`.

`load_model()` reads the archive with `allow_pickle=False` and validates weight shapes before returning the reconstructed network. If your model uses custom `ActivationLayer` subclasses, pass them via `custom_layers`:

```python
loaded_network = load_model("saved_models/model.npz", custom_layers={"Softplus": Softplus})
```

## Extending Snayu

Custom activations subclass `ActivationLayer` with a forward function and its derivative:

```python
import numpy as np
from Layer.ActivationLayer import ActivationLayer

class Softplus(ActivationLayer):
    def __init__(self):
        def softplus(x):
            return np.log(1 + np.exp(x))

        def softplus_prime(x):
            return 1 / (1 + np.exp(-x))

        super().__init__(softplus, softplus_prime)
```

Custom losses follow the same pattern using `LossLayer(loss_func, loss_func_prime)`, and custom layers can subclass `Layer` directly by implementing `forward()` and `backward()`.

## Examples

| Notebook | Description |
|---|---|
| [`Examples/xor.ipynb`](Examples/xor.ipynb) | Step-by-step walkthrough of setup, training, saving, and loading on XOR |
| [`Examples/universal_approximator.ipynb`](Examples/universal_approximator.ipynb) | Approximating a 2D surface $z = f(x, y)$ with a 3-hidden-layer Tanh network and generating the training GIF |

## Project Structure

```text
Snayu/
├── Layer/
│   ├── BaseLayer.py                 # Abstract Layer interface
│   ├── DenseLayer.py                # Fully connected layer with SGD update
│   ├── ActivationLayer.py           # Element-wise activation wrapper
│   ├── DropoutLayer.py              # Inverted dropout regularization
│   ├── SoftmaxLayer.py              # Softmax layer + Jacobian-vector backward
│   └── LossLayer.py                 # Loss wrapper base class
├── Functions/
│   ├── ActivationFunctions.py       # Sigmoid, ReLU, LeakyReLU, Tanh
│   └── LossFunctions.py             # MSE, MAE, BinaryCrossEntropy, CategoricalCrossEntropy
├── Network/
│   ├── train.py                     # Sample-by-sample SGD training loop
│   ├── predict.py                   # Forward inference pass
│   ├── save.py                      # Model serialization (.npz)
│   ├── load.py                      # Model deserialization (.npz)
│   └── utils.py                     # Accuracy helper and history plotting
├── Examples/
│   ├── xor.ipynb                    # XOR walkthrough (setup, train, save, load)
│   ├── universal_approximator.ipynb # 2D surface approximation demo
│   └── universal_approximator.gif   # Rendered surface learning animation
└── assets/
    └── snayu-banner.png
```

## Design Scope

Snayu is designed for readability and understanding how neural networks work under the hood rather than production throughput:

- Runs on CPU via NumPy using single-sample stochastic gradient descent (no mini-batching, GPU backend, or adaptive optimizers).
- Set `np.random.seed(...)` before constructing layers for reproducible weight initialization.
- Pass `plot=False` to `train()` in headless environments to suppress the Matplotlib window.

## Contributing

Issues and pull requests are welcome. Please keep additions minimal, dependency-free (NumPy + Matplotlib), and easy to read.

For video walkthroughs of the implementation, see the [Snayu YouTube series](https://www.youtube.com/@TheUnemployedEng).
