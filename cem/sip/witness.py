"""SIP witnesses: integral and proportional tests of residuals against instrument context."""

from collections.abc import Mapping
from typing import Self

import equinox as eqx
import jax
import jax.numpy as jnp
from efax import NormalNP, NormalVP
from tjax import JaxRealArray, RngStream

from cem.framework.graph import FixedParameter
from cem.perceptron.mlp import MLP
from cem.sip.gain import gain_gated
from cem.sip.parameters import MetaParameter, WitnessMultiplierParameter, balance_parameter
from cem.sip.settings import PurificationSettings


class _InstrumentPerceptron(eqx.Module):
    """A perceptron over encoded instruments, centred at the all-certain-zero context.

    Each Gaussian instrument coordinate enters as the pair (u, r) with r = 1 / (1 + σ²) and
    u = r m. The instruments enter held fixed, which leaves instrument fitting to each emitter's
    instrument loss. The all-certain-zero context, whose pairs all equal (0, 1), supplies neither
    displacement nor spread, so the output is centred there.

    Subclasses must not add constructor parameters, because `create` builds them with `cls(...)`.
    """

    perceptron: MLP

    @classmethod
    def create(
        cls,
        n: int,
        *,
        instrument_features: int,
        hidden_features: int | tuple[int, ...],
        streams: Mapping[str, RngStream],
    ) -> Self:
        """Build the perceptron for `n` channels from `instrument_features` instrument inputs."""
        return cls(
            perceptron=MLP.create(
                in_features=2 * instrument_features,
                out_features=2 * n,
                hidden_features=hidden_features,
                streams=streams,
            )
        )

    def centred_output(
        self,
        instruments: NormalNP,
        *,
        streams: Mapping[str, RngStream],
        inference: bool,
    ) -> JaxRealArray:
        """Subtract the perceptron output from its reference output, shape (n, 2).

        This sign convention lets the witness use target-minus-prediction residuals directly.
        The perceptron has no dropout, so the output is exactly zero at the reference.
        """
        encoded = _encode(jax.lax.stop_gradient(instruments))
        reference = jnp.concat([jnp.zeros_like(encoded[0]), jnp.ones_like(encoded[1])])
        batch = jnp.stack([jnp.concat(encoded), reference])
        output, reference_output = self.perceptron.infer(
            batch, streams=streams, inference=inference
        )
        return (reference_output - output).reshape(-1, 2)


class IntegralWitnessMap(_InstrumentPerceptron):
    """Map instrument messages to one bounded mean and one variance coefficient per channel.

    The integral witness accumulates instrument-predictable residuals into the correction that
    holds the prediction at the conditional moment restriction. It must stay finite and small for
    certain instruments with tiny displacements, treat every missing instrument alike regardless
    of its mean, and stay neutral for an instrument context that supplies neither displacement nor
    spread. See `sip-confounding-witness` in the thesis.
    """

    def infer(
        self,
        instruments: NormalNP,
        *,
        streams: Mapping[str, RngStream],
        inference: bool,
    ) -> JaxRealArray:
        """Return the integral witness, shape (n, 2), bounded to (-1, 1) by tanh."""
        return jnp.tanh(self.centred_output(instruments, streams=streams, inference=inference))


class ProportionalWitnessMap(_InstrumentPerceptron):
    """Estimate the gain-weighted conditional mean of each residual given the instruments.

    The estimate's scale carries information, so the output is unbounded. See
    `sip-proportional-witness` in the thesis.
    """

    def infer(
        self,
        instruments: NormalNP,
        *,
        streams: Mapping[str, RngStream],
        inference: bool,
    ) -> JaxRealArray:
        """Return the proportional witness, shape (n, 2)."""
        return self.centred_output(instruments, streams=streams, inference=inference)


def _encode(instruments: NormalNP) -> tuple[JaxRealArray, JaxRealArray]:
    """Return (u, r) from natural parameters, giving (0, 0) exactly at zero precision.

    With precision κ, r = κ / (1 + κ) and u = (m κ) / (1 + κ). Both stay bounded as κ grows.
    """
    precision = -2.0 * instruments.negative_half_precision
    scale = 1.0 / (1.0 + precision)
    return scale * instruments.mean_times_precision, scale * precision


def witness_residuals(target: NormalVP, prediction: NormalVP) -> JaxRealArray:
    """Return the target-minus-prediction residuals, shape (n, 2).

    The variance target is the expected squared error about the predicted mean. Each residual
    has zero expectation for a calibrated prediction. See `sip-witness-residuals` in the thesis.
    """
    mean_residual = target.mean - prediction.mean
    variance_residual = target.variance - prediction.variance + jnp.square(mean_residual)
    return jnp.stack([mean_residual, variance_residual], axis=-1)


def integral_witness_objective(
    residuals: JaxRealArray, witness: JaxRealArray, gain: JaxRealArray | None
) -> JaxRealArray:
    """Return the integral witness objective, the gain-weighted sum of residual-witness products.

    The prediction descends this objective with the witness held fixed, and the integral witness
    ascends it with the residuals held fixed; callers apply those stop-gradients. Without a gain,
    every channel has unit gain. See `sip-confounding-witness` in the thesis.

    Args:
        residuals: The mean and variance residuals, shape (n, 2).
        witness: The integral witness, shape (n, 2).
        gain: The gain observation, shape (n,), held fixed, or None.
    """
    return jnp.sum(gain_gated(residuals * witness, gain))


def proportional_witness_objective(
    residuals: JaxRealArray, witness: JaxRealArray, gain: JaxRealArray | None
) -> JaxRealArray:
    """Return the proportional witness objective, Σ γ (w δ - w² / 2).

    Ascending it with the residuals held fixed is a gain-weighted regression of the residuals on
    the instruments. Descending it with the witness held fixed descends the squared conditional
    moment. Callers apply those stop-gradients. Without a gain, every channel has unit gain. See
    `sip-proportional-witness` in the thesis.

    Args:
        residuals: The mean and variance residuals, shape (n, 2).
        witness: The proportional witness, shape (n, 2).
        gain: The gain observation, shape (n,), held fixed, or None.
    """
    return jnp.sum(gain_gated(witness * residuals - 0.5 * jnp.square(witness), gain))


def witness_norm_objective(
    witness: JaxRealArray, gain: JaxRealArray | None, multiplier: JaxRealArray
) -> JaxRealArray:
    """Return the witness norm objective, which bounds the integral witness's gain-weighted norm.

    The objective is the multiplier times the excess of the gain-weighted squared norm over mean
    gain. Descending this surrogate trains the witness map with the multiplier held fixed, and
    trains the multiplier to ascend on the excess with the witness held fixed. The two terms cancel
    in value, so the surrogate contributes gradients only. Without a gain, every channel has unit
    gain and the bound is one. See `sip-norm-constraint` in the thesis.

    Args:
        witness: The integral witness, shape (n, 2).
        gain: The gain observation, shape (n,), held fixed, or None.
        multiplier: The witness multiplier, a nonnegative scalar.
    """
    squared_norm = jnp.sum(gain_gated(jnp.square(witness), gain))
    norm_bound = 1.0 if gain is None else jnp.mean(jax.lax.stop_gradient(gain))
    excess = squared_norm - norm_bound
    fixed_multiplier = jax.lax.stop_gradient(multiplier)
    return fixed_multiplier * excess - multiplier * jax.lax.stop_gradient(excess)


class WitnessObjectives(eqx.Module):
    """The confounding objective and the objectives that train the two witnesses."""

    confounding_objective: JaxRealArray  # scalar; descended by the prediction
    integral_witness_objective: JaxRealArray  # scalar; ascended by the integral witness
    proportional_witness_objective: JaxRealArray  # scalar; ascended by the proportional witness
    witness_norm_objective: JaxRealArray  # scalar; descended by the integral witness

    @property
    def loss(self) -> JaxRealArray:
        """The scalar whose descent applies every witness-related update."""
        return (
            self.confounding_objective
            - self.integral_witness_objective
            - self.proportional_witness_objective
            + self.witness_norm_objective
        )


def witness_objectives(
    residuals: JaxRealArray,
    *,
    integral_witness: JaxRealArray,
    proportional_witness: JaxRealArray,
    gain: JaxRealArray | None,
    multiplier: JaxRealArray,
    integral_weight: JaxRealArray,
    damping_weight: JaxRealArray,
) -> WitnessObjectives:
    """Return the confounding objective and the witness objectives for one prediction.

    The confounding objective is the weighted sum of the two witness objectives with the witnesses
    held fixed; the prediction descends it. Each
    witness ascends its own objective with the residuals held fixed. See
    `sip-prediction-purification` and `sip-witness-learning` in the thesis.

    Args:
        residuals: The mean and variance residuals, shape (n, 2).
        integral_witness: The integral witness, shape (n, 2).
        proportional_witness: The proportional witness, shape (n, 2).
        gain: The gain observation, shape (n,), held fixed, or None for unit gain.
        multiplier: The witness multiplier, a nonnegative scalar.
        integral_weight: The nonnegative weight on the integral objective.
        damping_weight: The nonnegative weight on the proportional objective.
    """
    fixed_residuals = jax.lax.stop_gradient(residuals)
    fixed_integral = jax.lax.stop_gradient(integral_witness)
    fixed_proportional = jax.lax.stop_gradient(proportional_witness)
    confounding_objective = integral_weight * integral_witness_objective(
        residuals, fixed_integral, gain
    ) + damping_weight * proportional_witness_objective(residuals, fixed_proportional, gain)
    return WitnessObjectives(
        confounding_objective=confounding_objective,
        integral_witness_objective=integral_witness_objective(
            fixed_residuals, integral_witness, gain
        ),
        proportional_witness_objective=proportional_witness_objective(
            fixed_residuals, proportional_witness, gain
        ),
        witness_norm_objective=witness_norm_objective(integral_witness, gain, multiplier),
    )


class Witnesses(eqx.Module):
    """The integral and proportional witnesses that test one prediction's residuals.

    A nonnegative multiplier bounds the integral witness's norm. The fixed causal gain and the
    damping balance, a metaparameter, set the weights of the two objectives within the confounding
    objective (see `PurificationSettings`). The mismatch and TD-error circuits
    each hold one. See `sip-confounding-witness` and `sip-proportional-witness` in the thesis.
    """

    integral_map: IntegralWitnessMap
    proportional_map: ProportionalWitnessMap
    multiplier: WitnessMultiplierParameter  # scalar
    causal_gain: FixedParameter[JaxRealArray]  # scalar
    damping_balance: MetaParameter  # scalar

    @classmethod
    def create(
        cls,
        n: int,
        *,
        instrument_features: int,
        settings: PurificationSettings,
        causal_gain: float,
        streams: Mapping[str, RngStream],
    ) -> Witnesses:
        """Build witnesses for `n` channels from `instrument_features` instruments.

        The settings give the witness maps' hidden widths and the damping balance, and the causal
        gain scales both objectives' weights. The multiplier starts at zero, so the norm bound is
        inactive until the witness exceeds it.
        """
        return Witnesses(
            integral_map=IntegralWitnessMap.create(
                n,
                instrument_features=instrument_features,
                hidden_features=settings.integral_witness_hidden_features,
                streams=streams,
            ),
            proportional_map=ProportionalWitnessMap.create(
                n,
                instrument_features=instrument_features,
                hidden_features=settings.proportional_witness_hidden_features,
                streams=streams,
            ),
            multiplier=WitnessMultiplierParameter(jnp.zeros(())),
            causal_gain=FixedParameter(jnp.asarray(causal_gain, dtype=jnp.float64)),
            damping_balance=balance_parameter(settings.damping_balance),
        )

    def objective_weights(self) -> tuple[JaxRealArray, JaxRealArray]:
        """Return the integral and proportional objectives' weights.

        Their geometric mean is the causal gain, and the damping balance is their log ratio (see
        `PurificationSettings`).
        """
        gain = self.causal_gain.value
        half_balance = 0.5 * self.damping_balance.setting
        return gain * jnp.exp(-half_balance), gain * jnp.exp(half_balance)

    def infer(
        self,
        instruments: NormalNP,
        *,
        streams: Mapping[str, RngStream],
        inference: bool,
    ) -> tuple[JaxRealArray, JaxRealArray]:
        """Return the integral and proportional witnesses, each shape (n, 2)."""
        return (
            self.integral_map.infer(instruments, streams=streams, inference=inference),
            self.proportional_map.infer(instruments, streams=streams, inference=inference),
        )

    def objectives(
        self,
        residuals: JaxRealArray,
        instruments: NormalNP,
        *,
        gain: JaxRealArray | None,
        streams: Mapping[str, RngStream],
        inference: bool,
    ) -> WitnessObjectives:
        """Evaluate both witnesses on the instruments and score the residuals against them.

        See `witness_objectives`.

        Args:
            residuals: The mean and variance residuals, shape (n, 2).
            instruments: The instruments the witnesses read.
            gain: The gain observation, shape (n,), held fixed, or None for unit gain.
            streams: The random streams for the witness maps.
            inference: Whether the maps run in inference mode.
        """
        integral, proportional = self.infer(instruments, streams=streams, inference=inference)
        return self.score(
            residuals, integral_witness=integral, proportional_witness=proportional, gain=gain
        )

    def score(
        self,
        residuals: JaxRealArray,
        *,
        integral_witness: JaxRealArray,
        proportional_witness: JaxRealArray,
        gain: JaxRealArray | None,
    ) -> WitnessObjectives:
        """Score the residuals against witnesses already evaluated, with this module's weights.

        See `witness_objectives`.

        Args:
            residuals: The mean and variance residuals, shape (n, 2).
            integral_witness: The integral witness, shape (n, 2).
            proportional_witness: The proportional witness, shape (n, 2).
            gain: The gain observation, shape (n,), held fixed, or None for unit gain.
        """
        integral_weight, damping_weight = self.objective_weights()
        return witness_objectives(
            residuals,
            integral_witness=integral_witness,
            proportional_witness=proportional_witness,
            gain=gain,
            multiplier=self.multiplier.value,
            integral_weight=integral_weight,
            damping_weight=damping_weight,
        )
