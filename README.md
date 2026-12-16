<p align="center">
  <img src="https://raw.githubusercontent.com/The-UE/Snayu/main/assets/snayu-banner.png" alt="Snayu" width="720">
</p>
 
<p align="center">
  <strong>A lightweight neural network library built from scratch in pure NumPy.</strong>
</p>
 
<p align="center">
  <a href="https://pypi.org/project/snayu/"><img src="https://img.shields.io/pypi/v/snayu?label=PyPI" alt="PyPI version"></a>
  <a href="https://pypi.org/project/snayu/"><img src="https://img.shields.io/pypi/pyversions/snayu" alt="Supported Python versions"></a>
  <a href="https://github.com/The-UE/Snayu/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-2EA44F" alt="MIT License"></a>
  <a href="https://www.youtube.com/@TheUnemployedEng"><img src="https://img.shields.io/badge/YouTube-Video%20Series-FF0000?logo=youtube&logoColor=white" alt="Snayu video series on YouTube"></a>
</p>
 
---
 
## Introduction
 
**Snayu** (*"nerve"* in Bengali, স্নায়ু) is an educational Python package that implements feedforward neural networks from first principles using NumPy. Every forward pass, analytical derivative, backpropagation step, and SGD update is written explicitly, with no autograd engine and no ML framework underneath.
 
**The problem it addresses.** Deep learning frameworks hide the mathematics behind automatic differentiation, which makes it hard to see how a network actually learns. Snayu keeps every step visible and readable.
 
**Why it exists.** Snayu was built to teach and learn how neural networks work internally. It accompanies a [video series on YouTube](https://www.youtube.com/@TheUnemployedEng) that walks through the implementation from scratch.
 
**Primary use cases**
 
- Learning forward propagation, backpropagation, and SGD by reading and running real code.
- Prototyping small feedforward models for classification and regression.
- Experimenting with custom activations, losses, and layers without framework boilerplate.
 
<p align="center">
  <img src="https://raw.githubusercontent.com/The-UE/Snayu/main/assets/universal_approximator.gif" alt="Universal function approximation trained with Snayu" width="800">
  <br>
  <em>A <code>2 → 64 → 64 → 32 → 1</code> Tanh network learning a 2D surface, from <a href="https://github.com/The-UE/Snayu/blob/main/Examples/universal_approximator.ipynb">Examples/universal_approximator.ipynb</a>.</em>
</p>
 
## Table of Contents
 
- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Core Concepts](#core-concepts)
- [API Documentation](#api-documentation)
- [Examples](#examples)
- [Project Structure](#project-structure)
- [Dependencies](#dependencies)
- [Development Setup](#development-setup)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)
 
## Features
 
| Feature | Description |
|---|---|
| Pure NumPy core | Explicit forward passes, analytical derivatives, and SGD updates. No autograd. |
| Flat API | Everything is importable from `snayu`. Networks are plain Python lists of layers. |
| Built-in layers | `DenseLayer`, `ActivationLayer`, `DropoutLayer` (inverted dropout), `SoftmaxLayer`, `LossLayer`. |
| Activations | `Sigmoid`, `ReLU`, `LeakyReLU`, `Tanh`. |
| Losses | `MSE`, `MAE`, `BinaryCrossEntropy`, `CategoricalCrossEntropy`. |
| Automatic dropout mode | `train()` enables dropout while training and disables it afterward. `load_model()` returns models in inference mode. |
| Training plots | Per-epoch loss and accuracy logging with a dark-themed dual-axis Matplotlib chart. Log-scale loss and 300 DPI PNG export are available through `plot_history()`. |
| Safe persistence | `save_model()` and `load_model()` store versioned JSON architecture metadata and weights in one compressed `.npz` file, loaded with `allow_pickle=False`. |
| Extensible | Define custom activations, losses, and layers by subclassing `ActivationLayer`, `LossLayer`, or `Layer`. |
 
## Installation
 
```bash
pip install snayu
```
 
**Requirements:** Python 3.9 or newer. NumPy and Matplotlib are installed automatically (see [Dependencies](#dependencies)).
 
Verify the installation:
 
```python
import snayu
print(snayu.__version__)
```
 
To install from source, see [Development Setup](#development-setup).
 
## Quick Start
 
Train a small network to learn XOR, then run inference. The snippet is self-contained.
 
```python
import numpy as np
from snayu import DenseLayer, Sigmoid, MSE, train, predict
 
np.random.seed(42)  # reproducible weight initialization
 
# XOR dataset as column vectors: X -> (4, 2, 1), Y -> (4, 1, 1)
X = np.reshape([[0, 0], [0, 1], [1, 0], [1, 1]], (4, 2, 1))
Y = np.reshape([0, 1, 1, 0], (4, 1, 1))
 
# A network is a plain Python list of layers
network = [
    DenseLayer(2, 3),
    Sigmoid(),
    DenseLayer(3, 1),
    Sigmoid(),
]
 
history = train(network, MSE(), X, Y, epochs=3000, learning_rate=0.1, verbose=False, plot=False)
print(f"Final loss: {history['loss'][-1]:.6f} | Train acc: {history['accuracy'][-1]:.0%}")
 
for x, y in zip(X, Y):
    print(f"{x.ravel().tolist()} -> {predict(network, x).item():.4f} (target: {y.item()})")
```
 
Pass `plot=True` (the default) to display the loss and accuracy chart after training.
 
## Core Concepts
 
**Column-vector convention.** Snayu represents every sample as a column vector. A dense layer computes `Z = W @ X + b`.
 
| Tensor | Shape | Example |
|---|---|---|
| Single input sample | `(features, 1)` | `(2, 1)` for 2 input features |
| Single target sample | `(outputs, 1)` | `(1, 1)` for binary or regression; `(num_classes, 1)` one-hot for multi-class |
| Training set (`x_train`, `y_train`) | `(N, features, 1)` and `(N, outputs, 1)` | `(100, 2, 1)` and `(100, 1, 1)` |
| Vectorized inference (`predict` only) | `(features, N)` | `(2, 100)`: `N` column vectors side by side |
 
**Networks are lists of layers.** A network is a Python list such as `[DenseLayer(2, 3), Sigmoid(), DenseLayer(3, 1)]`. `predict()` runs the layers in order. Training runs them forward, then calls each layer's `backward(grad_output, learning_rate)` in reverse.
 
**Layers own their parameter updates.** There is no separate optimizer. `DenseLayer.backward()` applies the SGD update directly, which is why the backward signature includes `learning_rate`.
 
**Loss layers.** A `LossLayer` wraps a loss function and its derivative and is passed to `train()` separately from the network. Match the final layer to the loss:
 
| Task | Final layer | Loss | Target |
|---|---|---|---|
| Binary classification | `Sigmoid()` | `BinaryCrossEntropy()` | `{0, 1}` |
| Multi-class classification | `SoftmaxLayer()` | `CategoricalCrossEntropy()` | one-hot `(N, num_classes, 1)` |
| Regression | none (linear `DenseLayer`) | `MSE()` or `MAE()` | continuous |
 
**Training and inference modes.** `DropoutLayer` is active only while training. `train()` switches it on and then off again. `load_model()` returns layers with dropout off.
 
**Training procedure.** `train()` performs single-sample SGD (one update per sample). Accuracy uses a `0.5` threshold for single-output networks and `argmax` for multi-output networks.
 
## API Documentation
 
All public symbols are available from the package root (`from snayu import ...`) and from their submodules (`snayu.layer`, `snayu.functions`, `snayu.network`).
 
### Network utilities (`snayu.network`)
 
#### `train(network, loss_layer, x_train, y_train, epochs=10, learning_rate=0.01, verbose=True, plot=True)`
 
Trains a network with sample-by-sample SGD.
 
| Parameter | Type | Description |
|---|---|---|
| `network` | `list[Layer]` | Layers to train, in order. |
| `loss_layer` | `LossLayer` | Loss to minimize, e.g. `MSE()`. |
| `x_train` | `numpy.ndarray` | Inputs of shape `(N, features, 1)`. |
| `y_train` | `numpy.ndarray` | Targets of shape `(N, outputs, 1)`. |
| `epochs` | `int` | Number of passes over the data. Default `10`. |
| `learning_rate` | `float` | SGD step size. Default `0.01`. |
| `verbose` | `bool` | Log per-epoch loss and accuracy. Default `True`. |
| `plot` | `bool` | Display the training chart afterward. Default `True`. Set `False` in headless environments. |
 
**Returns:** `dict` with keys `"loss"` and `"accuracy"`, each a list with one value per epoch.
 
```python
history = train(network, MSE(), x_train, y_train, epochs=100, learning_rate=0.05, verbose=False, plot=False)
print(history["loss"][-1])
```
 
#### `predict(network, inputs)`
 
Runs a sequential forward pass through every layer.
 
| Parameter | Type | Description |
|---|---|---|
| `network` | `list[Layer]` | Layers to evaluate. |
| `inputs` | `numpy.ndarray` | A single sample `(features, 1)` or a batch of columns `(features, N)`. |
 
**Returns:** `numpy.ndarray` of network outputs. A `(features, N)` input yields `(outputs, N)`.
 
```python
y = predict(network, np.array([[0.0], [1.0]]))   # single sample -> (outputs, 1)
Y = predict(network, X_raw.T)                    # vectorized -> (outputs, N)
```
 
#### `save_model(network, filepath)`
 
Saves the architecture (versioned JSON metadata) and `DenseLayer` weights and biases to a compressed `.npz` file. Parent directories and the `.npz` extension are handled automatically.
 
| Parameter | Type | Description |
|---|---|---|
| `network` | `list[Layer]` | Network to save. |
| `filepath` | `str` | Destination path. |
 
**Returns:** the saved file path.
 
Only built-in layers and named `ActivationLayer` subclasses are serialized.
 
```python
path = save_model(network, "saved_models/model.npz")
```
 
#### `load_model(filepath, custom_layers=None)`
 
Loads a model saved with `save_model()`. Files are opened with `allow_pickle=False` and tensor shapes are validated. All `DropoutLayer` instances are set to `training = False`.
 
| Parameter | Type | Description |
|---|---|---|
| `filepath` | `str` | Path to a `.npz` model file. |
| `custom_layers` | `dict[str, type]`, optional | Maps class names to custom `ActivationLayer` subclasses used in the saved model. |
 
**Returns:** `list[Layer]`, the reconstructed network.
 
```python
network = load_model("saved_models/model.npz")
network = load_model("saved_models/model.npz", custom_layers={"Softplus": Softplus})
```
 
#### `plot_history(history, log_loss=False, save_path=None)`
 
Renders a dark-themed dual-axis chart of loss and accuracy from a `train()` history.
 
| Parameter | Type | Description |
|---|---|---|
| `history` | `dict` | The dictionary returned by `train()`. |
| `log_loss` | `bool` | Use a logarithmic loss axis. Default `False`. |
| `save_path` | `str`, optional | If provided, exports a 300 DPI PNG to this path. |
 
```python
plot_history(history, log_loss=True, save_path="training_curve.png")
```
 
### Layers (`snayu.layer`)
 
Every layer implements `forward(inputs)` and `backward(grad_output, learning_rate)`. `backward` returns the gradient with respect to the layer's inputs.
 
#### `Layer`
 
Abstract base class. Subclass it to create custom layers (see [Custom layer](#custom-layer)).
 
#### `DenseLayer(input_size, output_size)`
 
Fully connected layer computing `Z = W @ X + b`. Weights use a normal initialization scaled by `1 / sqrt(input_size)`, biases start at zero, and `backward` applies the SGD update.
 
| Parameter | Type | Description |
|---|---|---|
| `input_size` | `int` | Number of input features. |
| `output_size` | `int` | Number of output units. |
 
```python
layer = DenseLayer(4, 16)
```
 
#### `ActivationLayer(activation_func, activation_func_prime)`
 
Wraps an element-wise activation function and its derivative. The built-in activations subclass it.
 
| Parameter | Type | Description |
|---|---|---|
| `activation_func` | `Callable` | Element-wise function `f(x)`. |
| `activation_func_prime` | `Callable` | Its derivative `f'(x)`. |
 
#### `DropoutLayer(rate=0.5)`
 
Inverted dropout. `rate` must satisfy `0 <= rate < 1`. The layer starts with `training=True`. `train()` manages the flag, and you can set `layer.training = False` manually.
 
```python
DropoutLayer(rate=0.2)
```
 
#### `SoftmaxLayer()`
 
Numerically stable softmax along `axis=0`, with an exact Jacobian-vector product in the backward pass. Use it as the final layer for multi-class problems with `CategoricalCrossEntropy`.
 
#### `LossLayer(loss_func, loss_func_prime)`
 
Wraps a loss function and its derivative. Both callbacks take `(y_true, y_pred)`. The layer methods `forward(y_pred, y_true)` and `backward(y_pred, y_true)` take `(y_pred, y_true)`.
 
### Activations and losses (`snayu.functions`)
 
| Category | Classes | Submodule |
|---|---|---|
| Activations | `Sigmoid()`, `ReLU()`, `LeakyReLU(alpha=0.01)`, `Tanh()` | `snayu.functions.ActivationFunctions` |
| Losses | `MSE()`, `MAE()`, `BinaryCrossEntropy(eps=1e-12)`, `CategoricalCrossEntropy(eps=1e-12)` | `snayu.functions.LossFunctions` |
 
`eps` in the cross-entropy losses is a small constant that guards against `log(0)`.
 
## Examples
 
Each example is self-contained. Runnable notebooks are also available in [`Examples/`](https://github.com/The-UE/Snayu/tree/main/Examples):
 
| Notebook | Description |
|---|---|
| [`xor.ipynb`](https://github.com/The-UE/Snayu/blob/main/Examples/xor.ipynb) | Setup, training, saving, inspecting `.npz` metadata, and reloading on XOR. |
| [`fashion_mnist.ipynb`](https://github.com/The-UE/Snayu/blob/main/Examples/fashion_mnist.ipynb) | 10-class Fashion-MNIST (6,000 train / 1,000 test images) with a `784 → 128 → 64 → 10` ReLU + Dropout + Softmax network. Reaches 91.0% train / 85.4% test accuracy after 25 epochs. |
| [`universal_approximator.ipynb`](https://github.com/The-UE/Snayu/blob/main/Examples/universal_approximator.ipynb) | A 3-hidden-layer Tanh network approximating a 2D surface, with the training animation. |
 
### Binary classification
 
```python
import numpy as np
from snayu import DenseLayer, ReLU, Sigmoid, BinaryCrossEntropy, train, predict
 
np.random.seed(42)
 
# Synthetic 2D dataset: label 1 if x1 + x2 > 0 else 0
N = 120
X_raw = np.random.randn(N, 2)
Y_raw = (X_raw[:, 0] + X_raw[:, 1] > 0).astype(float)
 
x_train = X_raw.reshape(N, 2, 1)
y_train = Y_raw.reshape(N, 1, 1)
 
network = [
    DenseLayer(2, 8),
    ReLU(),
    DenseLayer(8, 1),
    Sigmoid(),
]
 
history = train(network, BinaryCrossEntropy(), x_train, y_train,
                epochs=40, learning_rate=0.05, verbose=False, plot=False)
 
# Vectorized evaluation: (2, N) -> (1, N)
probs = predict(network, X_raw.T)
acc = np.mean((probs.ravel() >= 0.5) == Y_raw)
print(f"Final loss: {history['loss'][-1]:.4f} | Accuracy: {acc:.1%}")
```
 
### Multi-class classification with dropout
 
```python
import numpy as np
from snayu import (
    DenseLayer, ReLU, DropoutLayer, SoftmaxLayer,
    CategoricalCrossEntropy, train, predict,
)
 
np.random.seed(42)
 
# Synthetic 3-class dataset: 120 samples, 4 features, 3 classes
num_classes = 3
centers = np.array([
    [2.0, 0.0, -1.0, 0.5],
    [-2.0, 1.5, 0.5, -1.0],
    [0.0, -2.0, 1.5, 1.5],
])
labels = np.repeat(np.arange(num_classes), 40)
X_raw = centers[labels] + 0.4 * np.random.randn(len(labels), 4)
 
# Shuffle and format as column vectors
perm = np.random.permutation(len(labels))
X_raw, labels = X_raw[perm], labels[perm]
x_train = X_raw.reshape(-1, 4, 1)
y_train = np.eye(num_classes)[labels].reshape(-1, num_classes, 1)
 
network = [
    DenseLayer(4, 16),
    ReLU(),
    DropoutLayer(rate=0.2),  # on during train(), off afterward
    DenseLayer(16, num_classes),
    SoftmaxLayer(),
]
 
history = train(network, CategoricalCrossEntropy(), x_train, y_train,
                epochs=30, learning_rate=0.02, verbose=False, plot=False)
 
# Vectorized inference: (4, N) -> (3, N)
probs = predict(network, X_raw.T)
preds = np.argmax(probs, axis=0)
print(f"Final loss: {history['loss'][-1]:.4f} | Accuracy: {np.mean(preds == labels):.1%}")
```
 
### Regression
 
```python
import numpy as np
from snayu import DenseLayer, Tanh, MSE, train, predict
 
np.random.seed(42)
 
# Learn y = sin(x) on [-pi, pi]
x_vals = np.linspace(-np.pi, np.pi, 64)
y_vals = np.sin(x_vals)
 
x_train = x_vals.reshape(-1, 1, 1)
y_train = y_vals.reshape(-1, 1, 1)
 
network = [
    DenseLayer(1, 16),
    Tanh(),
    DenseLayer(16, 16),
    Tanh(),
    DenseLayer(16, 1),  # linear output for continuous targets
]
 
history = train(network, MSE(), x_train, y_train,
                epochs=200, learning_rate=0.01, verbose=False, plot=False)
 
# Vectorized prediction: (1, 64) -> (1, 64)
y_pred = predict(network, x_vals.reshape(1, -1)).ravel()
mae = np.mean(np.abs(y_pred - y_vals))
print(f"Final MSE: {history['loss'][-1]:.6f} | Mean Abs Error: {mae:.4f}")
```
 
### Saving and loading a model
 
```python
import numpy as np
from snayu import DenseLayer, Sigmoid, predict, save_model, load_model
 
np.random.seed(42)
 
network = [DenseLayer(2, 3), Sigmoid(), DenseLayer(3, 1), Sigmoid()]
sample = np.array([[0.5], [-1.0]])
 
model_path = save_model(network, "saved_models/example_model.npz")
loaded_network = load_model(model_path)
 
assert np.allclose(predict(network, sample), predict(loaded_network, sample))
print(f"Saved and verified model at: {model_path}")
```
 
### Custom activation
 
Subclass `ActivationLayer` and pass the function and its derivative to `super().__init__()`. Register the class in `custom_layers` when loading a saved model.
 
```python
import numpy as np
from snayu import ActivationLayer, DenseLayer, predict, save_model, load_model
 
np.random.seed(42)
 
 
class Softplus(ActivationLayer):
    def __init__(self):
        def softplus(x):
            return np.logaddexp(0.0, x)
 
        def softplus_prime(x):
            return 1.0 / (1.0 + np.exp(-x))
 
        super().__init__(softplus, softplus_prime)
 
 
network = [DenseLayer(2, 4), Softplus(), DenseLayer(4, 1)]
sample = np.array([[0.5], [-1.0]])
orig_pred = predict(network, sample)
 
model_path = save_model(network, "saved_models/softplus_model.npz")
loaded_network = load_model(model_path, custom_layers={"Softplus": Softplus})
 
loaded_pred = predict(loaded_network, sample)
assert np.allclose(orig_pred, loaded_pred)
print(f"Custom activation prediction verified: {loaded_pred.item():.6f}")
```
 
### Custom loss
 
Subclass `LossLayer` and pass `(loss_func, loss_func_prime)` to `super().__init__()`. Both callbacks take `(y_true, y_pred)`.
 
```python
import numpy as np
from snayu import LossLayer, DenseLayer, Tanh, train
 
np.random.seed(42)
 
 
class HuberLoss(LossLayer):
    def __init__(self, delta=1.0):
        def huber(y_true, y_pred):
            err = y_pred - y_true
            abs_err = np.abs(err)
            quad = 0.5 * err ** 2
            lin = delta * (abs_err - 0.5 * delta)
            return np.mean(np.where(abs_err <= delta, quad, lin))
 
        def huber_prime(y_true, y_pred):
            err = y_pred - y_true
            return np.clip(err, -delta, delta) / y_true.size
 
        super().__init__(huber, huber_prime)
 
 
x_train = np.linspace(-1, 1, 32).reshape(-1, 1, 1)
y_train = 2.0 * x_train + 0.5
 
network = [DenseLayer(1, 8), Tanh(), DenseLayer(8, 1)]
history = train(network, HuberLoss(delta=1.0), x_train, y_train,
                epochs=50, learning_rate=0.05, verbose=False, plot=False)
print(f"Huber loss: {history['loss'][0]:.4f} -> {history['loss'][-1]:.4f}")
```
 
### Custom layer
 
Subclass `Layer` and implement `forward(self, inputs)` and `backward(self, grad_output, learning_rate)`. Custom `Layer` subclasses are not serialized by `save_model()`.
 
```python
import numpy as np
from snayu import Layer, DenseLayer, MSE, train
 
np.random.seed(42)
 
 
class ScaleLayer(Layer):
    def __init__(self, scale=1.0):
        self.scale = float(scale)
 
    def forward(self, inputs):
        self.inputs = inputs
        return inputs * self.scale
 
    def backward(self, grad_output, learning_rate):
        grad_scale = float(np.sum(grad_output * self.inputs))
        grad_input = grad_output * self.scale
        self.scale -= learning_rate * grad_scale
        return grad_input
 
 
x_train = np.linspace(-1, 1, 20).reshape(-1, 1, 1)
y_train = 3.0 * x_train
 
network = [DenseLayer(1, 1), ScaleLayer(scale=0.5)]
history = train(network, MSE(), x_train, y_train,
                epochs=50, learning_rate=0.05, verbose=False, plot=False)
print(f"Custom layer MSE: {history['loss'][0]:.4f} -> {history['loss'][-1]:.4f}")
```
 
## Project Structure
 
```text
Snayu/
├── pyproject.toml
├── LICENSE
├── README.md
├── src/
│   └── snayu/
│       ├── __init__.py            # Public API and __version__
│       ├── layer/                 # Layer implementations
│       │   ├── BaseLayer.py       # Abstract Layer interface
│       │   ├── DenseLayer.py      # Fully connected layer with SGD update
│       │   ├── ActivationLayer.py # Element-wise activation wrapper
│       │   ├── DropoutLayer.py    # Inverted dropout
│       │   ├── SoftmaxLayer.py    # Softmax with Jacobian-vector backward
│       │   └── LossLayer.py       # Loss wrapper base class
│       ├── functions/             # Built-in activations and losses
│       │   ├── ActivationFunctions.py
│       │   └── LossFunctions.py
│       └── network/               # Training, inference, persistence, plotting
│           ├── train.py
│           ├── predict.py
│           ├── save.py
│           ├── load.py
│           └── utils.py           # Accuracy helper and Matplotlib plotting
├── Examples/                      # Jupyter notebooks
├── saved_models/                  # Pretrained Fashion-MNIST model
└── assets/                        # Banner, poster, and animation
```
 
## Dependencies
 
| Package | Purpose |
|---|---|
| `numpy` | Numerical core: all forward and backward computation and `.npz` model storage. |
| `matplotlib` | Training-curve plotting in `train(plot=True)` and `plot_history()`. |
 
Snayu has no other runtime dependencies. The example notebooks may need additional packages, such as Jupyter.
 
## Development Setup
 
```bash
git clone https://github.com/The-UE/Snayu.git
cd Snayu
pip install -e .
```
 
The editable install exposes the `snayu` package from `src/`. Run the notebooks in `Examples/` to exercise the library end to end.
 
## Roadmap
 
**Implemented today:** everything described above.
 
**Not implemented.** Snayu currently has these limitations. Addressing them is a possible direction, not a commitment:
 
- Mini-batch training.
- Optimizers beyond plain SGD, such as momentum or Adam.
- Automatic serialization of custom `Layer` subclasses.
 
Out of scope by design: GPU support, an autograd engine, and convolutional, recurrent, normalization, or attention layers. Snayu favors readability over throughput. For production workloads, use a framework such as PyTorch or JAX.
 
## Contributing
 
Issues and pull requests are welcome at [github.com/The-UE/Snayu](https://github.com/The-UE/Snayu).
 
- **Report a bug or request a feature:** open an [issue](https://github.com/The-UE/Snayu/issues) with a minimal reproducible example, your Python version, and your Snayu version (`snayu.__version__`).
- **Contribute code:** fork the repository, create a branch, make your change, and open a pull request. For larger changes, open an issue first to discuss the approach.
- **Guidelines:** keep contributions minimal, readable, and free of dependencies beyond NumPy and Matplotlib.
 
## License
 
Released under the [MIT License](https://github.com/The-UE/Snayu/blob/main/LICENSE).
 