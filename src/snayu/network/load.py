import json
import os
import numpy as np

from snayu.layer.DenseLayer import DenseLayer
from snayu.layer.DropoutLayer import DropoutLayer
from snayu.layer.SoftmaxLayer import SoftmaxLayer
from snayu.functions.ActivationFunctions import Sigmoid, ReLU, LeakyReLU, Tanh


_FORMAT_VERSION = 1 #Library version(0.1.0)

_BUILTIN_ACTIVATIONS = {
    "Sigmoid": Sigmoid,
    "ReLU": ReLU,
    "Tanh": Tanh,
}


# ---- Step 1: Resolve and verify the source .npz path
def _resolve_filepath(filepath):
    filepath = os.fspath(filepath)
    if os.path.exists(filepath):  return filepath
    if not filepath.endswith(".npz") and os.path.exists(filepath + ".npz"):  return filepath + ".npz"
    raise FileNotFoundError(f"Model file not found: '{filepath}'")


# ---- Step 2: Read and validate the JSON blueprint from disk
def _read_metadata(layers_prams, filepath):
    if "__architecture__" not in layers_prams:
        raise ValueError(f"Invalid Snayu model file '{filepath}': missing architecture metadata.")
            
        

    metadata = json.loads(str(layers_prams["__architecture__"].item()))
    version = metadata.get("version")
    if version != _FORMAT_VERSION:
        raise ValueError( f"Unsupported model format version: {version} (expected {_FORMAT_VERSION})." )
    return metadata["layers"]


# ---- Step 3: Rebuild a single layer from its config dict and saved prams
def _deserialize_layer(idx, config, layers_prams, custom_layers):
    layer_type = config["type"]

    if layer_type == "DenseLayer":
        w_key = f"layer_{idx}_weights"
        b_key = f"layer_{idx}_biases"
        if w_key not in layers_prams or b_key not in layers_prams:
            raise ValueError( f"Corrupted model file: missing weights or biases for layer {idx}." )
               
        layer = DenseLayer(config["input_nodes"], config["output_nodes"])
        layer.weights = np.array(layers_prams[w_key], copy=True)
        layer.biases = np.array(layers_prams[b_key], copy=True)

        expected_w = (config["output_nodes"], config["input_nodes"])
        expected_b = (config["output_nodes"], 1)
        if layer.weights.shape != expected_w or layer.biases.shape != expected_b:
            raise ValueError( f"Corrupted model file: shape mismatch at DenseLayer {idx}."  )    
        return layer

    if layer_type == "DropoutLayer":
        layer = DropoutLayer(rate=config["rate"])
        layer.training = False  # loaded models default to inference mode
        return layer

    if layer_type == "SoftmaxLayer":
        return SoftmaxLayer()

    if layer_type == "LeakyReLU":
        return LeakyReLU(alpha=config["alpha"])

    if layer_type in _BUILTIN_ACTIVATIONS:
        return _BUILTIN_ACTIVATIONS[layer_type]()

    if layer_type in custom_layers:
        return custom_layers[layer_type]()

    raise ValueError(
        f"Unknown layer type '{layer_type}' at index {idx}. "
        "If this is a custom layer, pass it via custom_layers={'Name': Class}."
    )


# ---- Step 4: Rebuild every layer in order to reconstruct the full network
def _rebuild_network(layers_config, layers_prams, custom_layers):
    network = []
    for idx, config in enumerate(layers_config):
        layer = _deserialize_layer(idx, config, layers_prams, custom_layers)
        network.append(layer)
    return network


# ---- Main entry point: runs Steps 1 -> 4 in order
def load_model(filepath, custom_layers=None):
    """Load a Snayu network (architecture + trained weights) from a .npz file."""
    filepath = _resolve_filepath(filepath)                                      # Step 1
    custom_layers = custom_layers or {}

    with np.load(filepath, allow_pickle=False) as layers_prams:
        layers_config = _read_metadata(layers_prams, filepath)                  # Step 2
        network = _rebuild_network(layers_config, layers_prams, custom_layers)  # Steps 3 & 4

    return network
