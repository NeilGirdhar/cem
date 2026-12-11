"""Parameter roles assigned during SIP network construction."""

import math
from typing import Any, override

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import tree
from tjax import JaxRealArray
from tjax.dataclasses import dataclass
from tjax.gradient import (
    SGD,
    ChainedGradientTransformation,
    GenericGradientState,
    GradientTransformation,
)

from cem.framework.graph import LearnableParameter, Model, ParameterType, is_parameter

# The default learning rate of metaparameters, whose meta-loss signals are of order one. At this
# rate the uncertainty weight frees experiment 16's broad prediction and then decays to zero within
# a few thousand updates.
META_LEARNING_RATE = 1e-2
# The bounds that keep a metaparameter whose meta-loss cannot reach its target from growing without
# limit. A metaparameter that sits at a bound signals that its target is out of reach.
MINIMUM_WEIGHT = 1e-3
MAXIMUM_WEIGHT = 1e3
MAXIMUM_BALANCE = 4.0


class WitnessMultiplierParameter(LearnableParameter[JaxRealArray]):
    """A witness multiplier, projected onto the nonnegative reals after each update."""


class MetaParameter(LearnableParameter[JaxRealArray]):
    """A weight that no principle fixes, such as a loss weight, learned from its own meta-loss.

    The circuit reads it through `setting`, with gradients stopped, so the circuit's losses never
    train it; only its meta-loss does. It is updated by SGD at the meta learning rate and then
    projected into its bounds.
    """

    lower: float = eqx.field(static=True, default=-math.inf)
    upper: float = eqx.field(static=True, default=math.inf)

    @property
    def setting(self) -> JaxRealArray:
        """The value as the circuit reads it, with gradients stopped."""
        return jax.lax.stop_gradient(self.value)


class LogWeightParameter(MetaParameter):
    """A positive weight stored as its log, so that each meta-update scales it by a factor.

    A weight whose natural range spans orders of magnitude takes steps proportional to its size,
    and it cannot reach zero and stop there.
    """

    @property
    def weight(self) -> JaxRealArray:
        """The weight as the circuit reads it, with gradients stopped."""
        return jnp.exp(self.setting)


def multiplier_parameter(weight: float) -> MetaParameter:
    """Return a nonnegative weight, which can reach zero when its constraint is slack."""
    return MetaParameter(jnp.asarray(weight, dtype=jnp.float64), lower=0.0, upper=MAXIMUM_WEIGHT)


def log_weight_parameter(weight: float) -> LogWeightParameter:
    """Return a positive weight stored as its log."""
    return LogWeightParameter(
        jnp.log(jnp.asarray(weight, dtype=jnp.float64)),
        lower=math.log(MINIMUM_WEIGHT),
        upper=math.log(MAXIMUM_WEIGHT),
    )


def balance_parameter(balance: float) -> MetaParameter:
    """Return a signed log ratio between two weights."""
    return MetaParameter(
        jnp.asarray(balance, dtype=jnp.float64), lower=-MAXIMUM_BALANCE, upper=MAXIMUM_BALANCE
    )


@dataclass
class KeepMetaParametersInBounds(GradientTransformation[GenericGradientState, Model]):
    """Modify the updates so that every metaparameter stays within its bounds."""

    @override
    def init(self, parameters: Model) -> GenericGradientState:
        return GenericGradientState(None)

    @override
    def update(
        self,
        gradient: Model,
        state: GenericGradientState,
        parameters: Model | None = None,
        **extra_args: object,
    ) -> tuple[Model, GenericGradientState]:
        assert parameters is not None

        def project(update: object, parameter: object) -> object:
            if not isinstance(parameter, MetaParameter):
                return update
            assert isinstance(update, MetaParameter)
            value = parameter.value
            bounded = jnp.clip(value + update.value, parameter.lower, parameter.upper)
            return eqx.tree_at(lambda p: p.value, update, bounded - value)

        return tree.map(project, gradient, parameters, is_leaf=is_parameter), state


def meta_gradient_transformations(
    meta_learning_rate: float,
) -> list[tuple[ParameterType, GradientTransformation[Any, Model]]]:
    """Return the routing entry that updates metaparameters by SGD at the meta learning rate.

    Place it before any entry for `LearnableParameter`, since the first matching type wins. Each
    step is projected into the metaparameter's bounds.
    """
    return [
        (
            ParameterType(MetaParameter),
            ChainedGradientTransformation[Model](
                [SGD[Model](meta_learning_rate), KeepMetaParametersInBounds()]
            ),
        )
    ]
