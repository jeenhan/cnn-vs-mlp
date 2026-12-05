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

def sgd_update(params: dict, grads: dict, lr: float) -> dict:
    """
    Returns the updated model
    """
    return {k: params[k] - lr * grads[k] for k in params}


def train_step(params: dict, x: jax.Array, y: jax.Array, lr: float) -> tuple[dict, jax.Array]:
    """
    Returns the updated model and the loss before the update
    """
    loss, grads = jax.value_and_grad(loss_fn)(params, x, y)
    return sgd_update(params, grads, lr), loss
