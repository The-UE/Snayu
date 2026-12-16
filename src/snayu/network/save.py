import json
import os
import numpy as np

from snayu.layer.BaseLayer import Layer
from snayu.layer.DenseLayer import DenseLayer
from snayu.layer.DropoutLayer import DropoutLayer
from snayu.layer.SoftmaxLayer import SoftmaxLayer
from snayu.layer.ActivationLayer import ActivationLayer
from snayu.functions.ActivationFunctions import Sigmoid, ReLU, LeakyReLU, Tanh


_FORMAT_VERSION = "1" #Library version(0.1.0) 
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
        w = np.asarray(layer.weights)  # shape: (output_size, input_size)
        b = np.asarray(layer.biases)   # shape: (output_size, 1)
        config = {
            "type": "DenseLayer",
            "input_nodes": int(w.shape[1]),
            "output_nodes": int(w.shape[0]),
        }
        prams = {
            f"layer_{idx}_weights": w,
            f"layer_{idx}_biases": b,
        }
        return config, prams

    if isinstance(layer, LeakyReLU):
        return {"type": "LeakyReLU", "alpha": _extract_leaky_relu_alpha(layer)}, {}

    if isinstance(layer, DropoutLayer):
        return {"type": "DropoutLayer", "rate": float(layer.rate)}, {}

    if isinstance(layer, SoftmaxLayer):
        return {"type": "SoftmaxLayer"}, {}

    if isinstance(layer, _BUILTIN_ACTIVATIONS):
        return {"type": layer_type}, {}

    #custom activation layer subclass
    if type(layer) is not ActivationLayer and isinstance(layer, ActivationLayer):
        return {"type": layer_type, "custom": True}, {}

    raise TypeError(
        f"Cannot serialize layer at index {idx} of type '{layer_type}'. "
        "Built-in layers and named ActivationLayer subclasses are supported."
    )


# ---- Step 3: Collect configs and weights across every layer in the network
def _collect_network_data(network):
    layers_config = []
    layers_prams= {}

    for idx, layer in enumerate(network):
        config, weights = _serialize_layer(idx, layer)
        layers_config.append(config)
        layers_prams.update(weights)

    return layers_config, layers_prams


# ---- Step 4: Bundle blueprint JSON + weight arrays and write .npz to disk
def _write_on_disk(filepath, layers_config, layers_prams):
    metadata = {
        "version": _FORMAT_VERSION,
        "layers": layers_config,
    }
    layers_prams["__architecture__"] = np.array(json.dumps(metadata))
    np.savez_compressed(filepath, **layers_prams )


# ---- Main entry point: runs Steps 1 -> 4 in order
def save_model(network, filepath):
    """Save a Snayu network (architecture + trained weights) to a single .npz file."""
    filepath = _prepare_filepath(network, filepath)          # Step 1
    layers_config, layers_prams = _collect_network_data(network)   # Steps 2 & 3
    _write_on_disk(filepath, layers_config, layers_prams)          # Step 4
    return filepath

