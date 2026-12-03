"""Gain gating: weighting each channel's training signal by its participation."""

import jax
from tjax import JaxRealArray


def gain_gated(x: JaxRealArray, gain: JaxRealArray | None) -> JaxRealArray:
    """Weight each channel of `x` by the fixed gain, or return `x` unchanged without a gain.

    The gain has one entry per channel, shape (n,), and weights the leading axis of `x`, so it
    scales each row of an (n, k) array. It is held fixed, because differentiating a positive loss
    through it would favour reducing participation. See `sip-emitter-gain` in the thesis.
    """
    if gain is None:
        return x
    gain = jax.lax.stop_gradient(gain)
    return gain.reshape(gain.shape + (1,) * (x.ndim - gain.ndim)) * x
