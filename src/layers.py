"""Building bocks written with JAX primitives."""
import jax
import jax.numpy as jnp
import numpy as np

# Initialize weights and biases
def init_dense(rng, n_in: int, n_out: int) -> tuple[jax.Array, jax.Array]:
    W = rng.normal(size=(n_in, n_out)) * np.sqrt(2.0 / n_in)
    b = np.zeros(n_out)
    return jnp.array(W), jnp.array(b)

# Fully connected layer
def dense(W: jax.Array, b: jax.Array, x: jax.Array) -> jax.Array:
    """
    x: (batch, n_in)
    W: (n_in, n_out)
    Returns (batch, n_out)
    """
    return x @ W + b

def relu(x: jax.Array) -> jax.Array:
    return jnp.maximum(0, x)

# Raw scores -> probabilities
def softmax(logits: jax.Array) -> jax.Array:
    """
    scores: (64, 10)
    Returns (64, 10); Each row sums to 1.
    """
    logits = logits - jnp.max(logits, axis=-1, keepdims=True)
    e = jnp.exp(logits)
    return e / jnp.sum(e, axis=-1, keepdims=True)

# Log of softmax
def log_softmax(logits: jax.Array) -> jax.Array:
    logits = logits - jnp.max(logits, axis=-1, keepdims=True)
    return logits - jnp.log(jnp.sum(jnp.exp(logits), axis=-1, keepdims=True))

# Average cross-entropy loss over a batch
def cross_entropy(logits: jax.Array, labels: jax.Array) -> jax.Array:
    """
    logits: (N, C)
    labels: (N,)
    Returns a scalar.
    """
    log_probs = log_softmax(logits)
    correct = log_probs[jnp.arange(logits.shape[0]), labels]
    return -jnp.mean(correct)
