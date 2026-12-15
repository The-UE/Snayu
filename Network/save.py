import json
import os
import numpy as np

from Layer.BaseLayer import Layer
from Layer.DenseLayer import DenseLayer
from Layer.DropoutLayer import DropoutLayer
from Layer.SoftmaxLayer import SoftmaxLayer
from Layer.ActivationLayer import ActivationLayer
from Functions.ActivationFunctions import Sigmoid, ReLU, LeakyReLU, Tanh


_FORMAT_VERSION = 1
_BUILTIN_ACTIVATIONS = (Sigmoid, ReLU, Tanh)


# ---- Step 1: Validate inputs & prepare the destination .npz path
def _prepare_filepath(network, filepath):
    if not isinstance(network, (list, tuple)) or len(network) == 0:
        raise ValueError("network must be a non-empty list of Layer instances.")

    filepath = os.fspath(filepath)
    if not filepath.endswith(".npz"):
        filepath += ".npz"

    parent = os.path.dirname(filepath)
    if parent:
        os.makedirs(parent, exist_ok=True)

    return filepath


# ---- Step 2: Convert a single layer into (config_dict, weight_arrays_dict)
def _to_numpy(arr):
    if hasattr(arr, "get"):   # supports GPU arrays (e.g. CuPy)
        return arr.get()
    return np.asarray(arr)


def _extract_leaky_relu_alpha(layer):
    if hasattr(layer, "alpha"):
        return float(layer.alpha)
    return float(layer.activation_prime(np.array([-1.0]))[0])   # f'(-1) == alpha


def _serialize_layer(idx, layer):
    if not isinstance(layer, Layer):
        raise TypeError(
            f"Element at index {idx} is not a Layer instance: {type(layer).__name__}"
        )

    layer_type = type(layer).__name__

    if isinstance(layer, DenseLayer):
        w = _to_numpy(layer.weights)   # shape: (output_size, input_size)
        b = _to_numpy(layer.biases)    # shape: (output_size, 1)
        config = {
            "type": "DenseLayer",
            "input_size": int(w.shape[1]),
            "output_size": int(w.shape[0]),
        }
        weights = {
            f"layer_{idx}_weights": w,
            f"layer_{idx}_biases": b,
        }
        return config, weights

    if isinstance(layer, LeakyReLU):
        return {"type": "LeakyReLU", "alpha": _extract_leaky_relu_alpha(layer)}, {}

    if isinstance(layer, DropoutLayer):
        return {"type": "DropoutLayer", "rate": float(layer.rate)}, {}

    if isinstance(layer, SoftmaxLayer):
        return {"type": "SoftmaxLayer"}, {}

    if isinstance(layer, _BUILTIN_ACTIVATIONS):
        return {"type": layer_type}, {}

    if type(layer) is not ActivationLayer and isinstance(layer, ActivationLayer):
        # User-defined ActivationLayer subclass (e.g. Softplus)
        return {"type": layer_type, "custom": True}, {}

    raise TypeError(
        f"Cannot serialize layer at index {idx} of type '{layer_type}'. "
        "Built-in layers and named ActivationLayer subclasses are supported."
    )


# ---- Step 3: Collect configs and weights across every layer in the network
def _collect_network_data(network):
    layers_config = []
    arrays = {}

    for idx, layer in enumerate(network):
        config, weights = _serialize_layer(idx, layer)
        layers_config.append(config)
        arrays.update(weights)

    return layers_config, arrays


# ---- Step 4: Bundle blueprint JSON + weight arrays and write .npz to disk
def _write_archive(filepath, layers_config, arrays):
    metadata = {
        "version": _FORMAT_VERSION,
        "layers": layers_config,
    }
    arrays["__architecture__"] = np.array(json.dumps(metadata))
    np.savez_compressed(filepath, **arrays)


# ---- Main entry point: runs Steps 1 -> 4 in order
def save_model(network, filepath):
    """Save a Snayu network (architecture + trained weights) to a single .npz file."""
    filepath = _prepare_filepath(network, filepath)          # Step 1
    layers_config, arrays = _collect_network_data(network)   # Steps 2 & 3
    _write_archive(filepath, layers_config, arrays)          # Step 4
    return filepath
