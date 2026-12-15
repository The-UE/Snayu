<p align="center">
  <img src="assets/snayu-banner.png" alt="Snayu" width="720">
</p>

<p align="center">
<<<<<<< HEAD
  <a href="https://www.youtube.com/playlist?list=PLCqb7LcK1izU">
    <img src="https://img.shields.io/badge/YouTube-Video%20Series-red?logo=youtube&logoColor=white" alt="Snayu Video Series on YouTube">
=======
  <a href="https://www.youtube.com/@TheUnemployedEng">
    <img src="https://img.shields.io/badge/YouTube-Watch%20the%20Video%20Series-red?logo=youtube&logoColor=white" alt="Watch the Snayu video series on YouTube">
>>>>>>> 3ddeeb85ed43258f8849d3cf64dfe93e92c3ace4
  </a>
</p>

**Snayu** (*"nerve"* in Bengali) is a minimal neural network library built from scratch using only NumPy. Every forward pass, backward pass, gradient computation, and weight update is written explicitly without autograd or external deep learning frameworks.

![Universal function approximation trained with Snayu](Examples/universal_approximator.gif)

*A `2 -> 64 -> 64 -> 32 -> 1` Tanh network trained with Snayu to approximate a 2D surface. See [`Examples/universal_approximator.ipynb`](Examples/universal_approximator.ipynb).*

---

## Components

| Module | Contents |
|---|---|
| `Layer` | `Layer` (ABC), `DenseLayer`, `ActivationLayer`, `DropoutLayer`, `SoftmaxLayer`, `LossLayer` |
| `Functions` | Activations: `Sigmoid`, `ReLU`, `LeakyReLU`, `Tanh` <br> Losses: `MSE`, `MAE`, `BinaryCrossEntropy`, `CategoricalCrossEntropy` |
| `Network` | `train()`, `predict()`, `save_model()`, `load_model()`, `plot_history()` |

---

## Setup

Requires Python 3.9+ (developed on Python 3.11).

```bash
git clone https://github.com/TheUnemployedEngineer/Snayu
cd Snayu

python -m venv .env
.env\Scripts\activate          # Windows
# source .env/bin/activate     # macOS / Linux

pip install numpy matplotlib jupyter pillow
```

> `numpy` and `matplotlib` are required by the core library. `jupyter` is required to run the notebooks, and `pillow` is only needed to export the GIF in `universal_approximator.ipynb`.

---

## Quick Start

Start with [`Examples/xor.ipynb`](Examples/xor.ipynb), which walks through **Setup**, **Train**, **Save**, and **Load** on the XOR problem:

```bash
jupyter notebook Examples/xor.ipynb
```

If using VS Code, open `Examples/xor.ipynb`, select the `.env` Python interpreter as the notebook kernel, and run all cells.

---

## Usage

### Defining and training a network

A network in Snayu is a Python list of `Layer` instances. Data flows forward from index `0` to `-1`, and gradients propagate backward in reverse.

```python
import numpy as np
from Layer.DenseLayer import DenseLayer
from Layer.DropoutLayer import DropoutLayer
from Functions.ActivationFunctions import ReLU, Sigmoid
from Functions.LossFunctions import BinaryCrossEntropy
from Network.train import train
from Network.predict import predict

X = np.reshape([[0, 0], [0, 1], [1, 0], [1, 1]], (4, 2, 1))
Y = np.reshape([0, 1, 1, 0], (4, 1, 1))

network = [
    DenseLayer(2, 8),
    ReLU(),
    DropoutLayer(rate=0.2),
    DenseLayer(8, 1),
    Sigmoid(),
]

history = train(
    network,
    BinaryCrossEntropy(),
    X,
    Y,
    epochs=1000,
    learning_rate=0.05,
    verbose=False,
    plot=True,
)

prediction = predict(network, X[0])
```

### Data shape convention

Snayu operates on **column vectors**, one sample at a time:

- Single input: `(features, 1)`
- Single target: `(outputs, 1)`
- Dataset: `X` with shape `(num_samples, features, 1)`, `Y` with shape `(num_samples, outputs, 1)`

For multi-class classification, end the network with `SoftmaxLayer()`, train with `CategoricalCrossEntropy()`, and provide one-hot targets of shape `(num_classes, 1)`.

`DropoutLayer` is automatically enabled during `train()` and disabled afterward for inference.

### Saving and loading models

Models are saved as a single compressed `.npz` archive containing the JSON layer architecture (`__architecture__`) and binary NumPy arrays for each `DenseLayer`'s weights and biases. Loading uses `allow_pickle=False`.

```python
from Network.save import save_model
from Network.load import load_model

save_model(network, "saved_models/model.npz")
loaded_network = load_model("saved_models/model.npz")
```

For user-defined `ActivationLayer` subclasses, pass a class mapping when loading:

```python
loaded_network = load_model("saved_models/model.npz", custom_layers={"Softplus": Softplus})
```

---

## Examples

- [`Examples/xor.ipynb`](Examples/xor.ipynb) — End-to-end walkthrough of setup, training, saving, and loading on XOR.
- [`Examples/universal_approximator.ipynb`](Examples/universal_approximator.ipynb) — Approximating a 2D surface $z = f(x, y)$ with a 3-hidden-layer Tanh network and rendering the learning animation.

---

## Extending Snayu

All layers implement the `Layer` interface defined in [`Layer/BaseLayer.py`](Layer/BaseLayer.py):

```python
class Layer(ABC):
    @abstractmethod
    def forward(self, inputs): ...

    @abstractmethod
    def backward(self, grad_output, learning_rate): ...
```

Custom activations can subclass `ActivationLayer` with a forward function and its derivative:

```python
import numpy as np
from Layer.ActivationLayer import ActivationLayer

class Softplus(ActivationLayer):
    def __init__(self):
        super().__init__(
            lambda x: np.log(1 + np.exp(x)),
            lambda x: 1 / (1 + np.exp(-x)),
        )
```

Custom losses follow the same pattern via `LossLayer(loss_func, loss_func_prime)`.

---

## Project Structure

```text
Snayu/
├── Layer/
│   ├── BaseLayer.py                 # Abstract Layer base class
│   ├── DenseLayer.py                # Fully connected layer (weights, biases, SGD update)
│   ├── ActivationLayer.py           # Element-wise activation wrapper
│   ├── DropoutLayer.py              # Inverted dropout regularization
│   ├── SoftmaxLayer.py              # Numerically stable softmax + Jacobian-vector backward
│   └── LossLayer.py                 # Base wrapper for loss functions and derivatives
├── Functions/
│   ├── ActivationFunctions.py       # Sigmoid, ReLU, LeakyReLU, Tanh
│   └── LossFunctions.py             # MSE, MAE, BinaryCrossEntropy, CategoricalCrossEntropy
├── Network/
│   ├── train.py                     # Sample-by-sample SGD training loop
│   ├── predict.py                   # Forward inference pass
│   ├── save.py                      # Save network architecture and weights to .npz
│   ├── load.py                      # Load saved .npz model into a layer list
│   └── utils.py                     # Accuracy evaluation and training history plot
├── Examples/
│   ├── xor.ipynb                    # XOR walkthrough (setup, train, save, load)
│   ├── universal_approximator.ipynb # 2D surface approximation demo
│   └── universal_approximator.gif   # Rendered animation
└── assets/
    └── snayu-banner.png
```

---

## Scope & Limitations

- Built for clarity and education rather than throughput.
- Training runs single-sample SGD on CPU (no mini-batching, GPU backend, or adaptive optimizers).
- Weights are initialized randomly; set `np.random.seed(...)` for reproducible runs.
- `train()` displays a Matplotlib figure when finished; pass `plot=False` to disable plotting.

## Video Series

The accompanying walkthrough series is available on [YouTube](https://www.youtube.com/@TheUnemployedEng).
