import jax

from src.layers import cross_entropy
from src.models import mlp_forward


def loss_fn(params: dict, x: jax.Array, y: jax.Array) -> jax.Array:
    """
    params: {"W1": ..., "b1": ..., "W2": ..., "b2": ...} with shapes (784, 128), (128,), (128, 10), (10,)
    x: a batch of images
    y: their labels
    """
    logits = mlp_forward(params, x)
    return cross_entropy(logits, y)
