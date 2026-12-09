"""LoRA for GenCeption's stacked NNX attention projections."""


from flax import nnx
import jax
import jax.numpy as jnp


class StackedLoRALinear(nnx.Module):
    """Wrap a Linear; scan slices the leading layer axis before each call."""

    def __init__(self, base, rank, alpha, key):
        self.base = base
        self.scale = alpha / rank
        layers, inputs, outputs = base.kernel.shape
        self.lora_a = nnx.LoRAParam(
            jax.random.normal(key, (layers, inputs, rank), dtype=jnp.float32) * 0.01)
        self.lora_b = nnx.LoRAParam(jnp.zeros((layers, rank, outputs), dtype=jnp.float32))

    def __call__(self, x):
        dtype = self.base.dtype or x.dtype
        delta = ((x.astype(dtype) @ self.lora_a[...].astype(dtype))
                 @ self.lora_b[...].astype(dtype))
        return self.base(x) + self.scale * delta


def install_attention_lora(transformer, rank=16, alpha=16.0, seed=0):
    """Add independent adapters to each layer; B=0 preserves initial outputs."""
    keys = iter(jax.random.split(jax.random.key(seed), 8))
    targets = []
    for attention_name in ("attn1", "attn2"):
        attention = getattr(transformer.blocks, attention_name)
        for projection in ("query", "key", "value", "proj_attn"):
            base = getattr(attention, projection)
            if not isinstance(base, nnx.Linear) or len(base.kernel.shape) != 3:
                raise TypeError(f"Expected stacked Linear: {attention_name}.{projection}")
            setattr(attention, projection, StackedLoRALinear(base, rank, alpha, next(keys)))
            targets.append(f"blocks.{attention_name}.{projection}")
    return targets
