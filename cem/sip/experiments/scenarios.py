"""Structural causal models that generate data for the SIP identification experiments."""

import math
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from tjax import JaxArray, JaxRealArray, KeyArray


class InstrumentChainSample(eqx.Module):
    """One draw of the parents' injected noise, the confounders, and the chain they drive."""

    injected_noise: JaxRealArray  # (k,), one entry for each parent
    confounders: JaxRealArray  # (depth,), one for each hop
    oracle_first_stages: JaxRealArray  # (depth,), each feature's mean given the injected noise
    features: JaxRealArray  # (depth + 1,), the chain's features and then the final outcome


class InstrumentChainScenario(eqx.Module):
    """A chain of non-controllable features that inherit experimental variation from its parents.

    Each parent injects standard normal noise, which reaches the first feature through the
    first-stage coefficients. Each feature causes the next with the same effect, and the last
    feature causes a final outcome. Hop d is the effect of feature d on its successor. A standard
    normal confounder for each hop drives both of its features, so regressing the successor on the
    feature is biased. The noise reaches each feature's successor only through that feature, so it
    identifies every hop's effect. A zero first-stage coefficient makes a parent irrelevant.

    A nonzero bypass coefficient lets a parent's noise also reach the first feature's successor
    directly, which violates the exclusion restriction for the first hop. That parent must then be
    a second regressor to identify both paths.
    """

    first_stage: tuple[float, ...] = eqx.field(static=True, default=(1.0, 0.5, 0.0))
    depth: int = eqx.field(static=True, default=1)
    effect: float = eqx.field(static=True, default=1.5)
    feature_confounding: float = eqx.field(static=True, default=1.0)
    successor_confounding: float = eqx.field(static=True, default=-2.0)
    noise: float = eqx.field(static=True, default=0.5)
    bypass: tuple[float, ...] | None = eqx.field(static=True, default=None)

    def __check_init__(self) -> None:  # ruff:ignore[bad-dunder-method-name]
        if self.bypass is not None and len(self.bypass) != self.n_parents:
            msg = f"Expected one bypass coefficient for each of {self.n_parents} parents"
            raise ValueError(msg)

    @property
    def n_parents(self) -> int:
        return len(self.first_stage)

    def sample(self, key: KeyArray) -> InstrumentChainSample:
        noise_key, confounder_key, disturbance_key = jr.split(key, 3)
        injected_noise = jr.normal(noise_key, (self.n_parents,))
        confounders = jr.normal(confounder_key, (self.depth,))
        disturbances = self.noise * jr.normal(disturbance_key, (self.depth + 1,))
        first_stage = jnp.vecdot(jnp.asarray(self.first_stage), injected_noise)
        features = [first_stage + self.feature_confounding * confounders[0] + disturbances[0]]
        oracle_first_stages = [first_stage]
        for hop in range(self.depth):
            successor = (
                self.effect * features[-1]
                + self.successor_confounding * confounders[hop]
                + disturbances[hop + 1]
            )
            if hop == 0 and self.bypass is not None:
                successor += jnp.vecdot(jnp.asarray(self.bypass), injected_noise)
            if hop + 1 < self.depth:
                successor += self.feature_confounding * confounders[hop + 1]
                oracle_first_stages.append(self.effect * oracle_first_stages[-1])
            features.append(successor)
        return InstrumentChainSample(
            injected_noise=injected_noise,
            confounders=confounders,
            oracle_first_stages=jnp.stack(oracle_first_stages),
            features=jnp.stack(features),
        )


class ConfoundedPredictionSample(eqx.Module):
    """One draw of the parents' injected noise, the confounder, the parents, and the target."""

    injected_noise: JaxRealArray  # (k,)
    confounder: JaxRealArray  # scalar
    parents: JaxRealArray  # (k,)
    target: JaxRealArray  # scalar


class ConfoundedPredictionScenario(eqx.Module):
    """Parents with injected noise and a target that they cause, all driven by one confounder.

    Each parent is its own standard normal noise plus the confounder and a disturbance. The target
    is a structural function of the parents plus the confounder and a disturbance. Regressing the
    target on the parents is biased; each parent's noise identifies its effect.

    The structural function weights each parent by its effect, after applying tanh when the
    scenario is nonlinear. The confounder and disturbance enter additively in either case.
    """

    effects: tuple[float, ...] = eqx.field(static=True, default=(1.5,))
    parent_confounding: float = eqx.field(static=True, default=1.0)
    target_confounding: float = eqx.field(static=True, default=-2.0)
    noise: float = eqx.field(static=True, default=0.5)
    nonlinear: bool = eqx.field(static=True, default=False)

    @property
    def n_parents(self) -> int:
        return len(self.effects)

    def structural_mean(self, parents: JaxRealArray) -> JaxRealArray:
        """Return the target's mean when the parents are set by intervention, shape (...).

        Args:
            parents: The parents' values, shape (..., k).
        """
        transformed = jnp.tanh(parents) if self.nonlinear else parents
        return transformed @ jnp.asarray(self.effects)

    def observational_mean(self, parents: JaxRealArray) -> JaxRealArray:
        """Return the target's mean given the observed parents, shape (...).

        The parents carry information about the confounder. All the noise is Gaussian, so the
        confounder's conditional mean is linear in the parents.

        Args:
            parents: The parents' values, shape (..., k).
        """
        return self.structural_mean(parents) + self.target_confounding * (
            parents @ jnp.asarray(self._confounder_weights())
        )

    def causal_residual_second_moment(self, parents: JaxRealArray) -> JaxRealArray:
        """Return the target's mean squared deviation from its causal mean given the parents.

        The deviation is the confounder's and the disturbance's contribution to the target. The
        parents carry information about the confounder, so its conditional mean adds a term that
        grows with the parents. Under intervention, the mean squared deviation is instead the
        interventional variance.

        Args:
            parents: The parents' values, shape (..., k).
        """
        weights = self._confounder_weights()
        confounder_variance = 1.0 - self.parent_confounding * float(np.sum(weights))
        confounder_mean = parents @ jnp.asarray(weights)
        return (
            self.target_confounding**2 * (confounder_variance + jnp.square(confounder_mean))
            + self.noise**2
        )

    def interventional_variance(self) -> float:
        """Return the target's variance when the parents are set by intervention.

        Setting the parents leaves only the confounder and the disturbance to vary the target.
        """
        return self.target_confounding**2 + self.noise**2

    def observational_variance(self) -> float:
        """Return the target's variance about its best linear prediction from the parents.

        The parents carry information about the confounder, so this is smaller than the
        interventional variance. The closed form requires a linear structural function.
        """
        if self.nonlinear:
            msg = "The observational variance has a closed form only for linear effects"
            raise ValueError(msg)
        effects = np.asarray(self.effects)
        ones = np.ones_like(effects)
        parent_covariance = self._parent_covariance()
        confounded = self.parent_confounding * self.target_confounding
        covariance = parent_covariance @ effects + confounded * ones
        target_variance = (
            effects @ parent_covariance @ effects
            + 2.0 * confounded * float(np.sum(effects))
            + self.interventional_variance()
        )
        return float(target_variance - covariance @ np.linalg.solve(parent_covariance, covariance))

    def sample(self, key: KeyArray) -> ConfoundedPredictionSample:
        noise_key, confounder_key, parent_key, target_key = jr.split(key, 4)
        injected_noise = jr.normal(noise_key, (self.n_parents,))
        confounder = jr.normal(confounder_key, ())
        parents = (
            injected_noise
            + self.parent_confounding * confounder
            + self.noise * jr.normal(parent_key, (self.n_parents,))
        )
        target = (
            self.structural_mean(parents)
            + self.target_confounding * confounder
            + self.noise * jr.normal(target_key, ())
        )
        return ConfoundedPredictionSample(
            injected_noise=injected_noise, confounder=confounder, parents=parents, target=target
        )

    def samples(self, key: KeyArray, examples: int) -> ConfoundedPredictionSample:
        """Return independent draws, each field with a leading axis of length `examples`."""
        return jax.vmap(self.sample)(jr.split(key, examples))

    def _confounder_weights(self) -> np.ndarray:
        """Return the coefficients of the confounder's conditional mean on the parents."""
        ones = np.ones(self.n_parents)
        return self.parent_confounding * np.linalg.solve(self._parent_covariance(), ones)

    def _parent_covariance(self) -> np.ndarray:
        ones = np.ones(self.n_parents)
        return (1.0 + self.noise**2) * np.eye(self.n_parents) + (
            self.parent_confounding**2 * np.outer(ones, ones)
        )


class EndogenousGainSample(eqx.Module):
    """One draw of a confounded prediction sample, the gain instrument, and the observed gain."""

    prediction: ConfoundedPredictionSample
    gain_noise: JaxRealArray  # scalar
    gain: JaxRealArray  # scalar


class GainMoments(eqx.Module):
    """The population moments of a prediction's gain-weighted residuals given the instruments.

    Each has the shape of the instrument draws.
    """

    mean: JaxRealArray  # E[γ δ₁ | Ỹ₁, γ̃]
    variance: JaxRealArray  # E[γ δ₂ | Ỹ₁, γ̃]
    gain: JaxRealArray  # E[γ | γ̃]


class EndogenousGainScenario(eqx.Module):
    """A one-parent confounded prediction scenario with an additive gain.

    The observed gain is f(U) + γ̃, where f(U) = 0.5 + κ tanh(U), U is the confounder, and the gain
    instrument γ̃ is drawn uniformly from [-0.2, 0.2] independently of everything else. With κ = 0,
    the gain is exogenous. With κ > 0, it depends on the confounder, and weighting by gain shifts
    the confounder's gain-weighted mean by an amount that varies with γ̃.
    """

    prediction: ConfoundedPredictionScenario = eqx.field(
        static=True, default_factory=ConfoundedPredictionScenario
    )
    gain_confounding: float = eqx.field(static=True, default=0.0)  # κ
    base_gain: float = eqx.field(static=True, default=0.5)
    gain_noise_width: float = eqx.field(static=True, default=0.2)

    def __check_init__(self) -> None:  # ruff:ignore[bad-dunder-method-name]
        if self.prediction.n_parents != 1 or self.prediction.nonlinear:
            msg = "EndogenousGainScenario needs a linear one-parent prediction scenario"
            raise ValueError(msg)
        if self.gain_confounding + self.gain_noise_width >= self.base_gain:
            msg = "The gain must stay positive"
            raise ValueError(msg)

    def sample(self, key: KeyArray) -> EndogenousGainSample:
        prediction_key, gain_key = jr.split(key)
        prediction = self.prediction.sample(prediction_key)
        width = self.gain_noise_width
        gain_noise = jr.uniform(gain_key, (), minval=-width, maxval=width)
        return EndogenousGainSample(
            prediction=prediction,
            gain_noise=gain_noise,
            gain=self._confounded_gain(prediction.confounder) + gain_noise,
        )

    def samples(self, key: KeyArray, examples: int) -> EndogenousGainSample:
        """Return independent draws, each field with a leading axis of length `examples`."""
        return jax.vmap(self.sample)(jr.split(key, examples))

    def gain_weighted_confounder_mean(self, gain_noise: JaxRealArray) -> JaxRealArray:
        """Return m(γ̃), the gain-weighted mean of the confounder at each gain instrument value."""
        gain_mean, confounder_moment, _ = self._gain_confounder_moments()
        return confounder_moment / (gain_mean + gain_noise)

    def population_moments(
        self,
        *,
        slope: float,
        intercept: float,
        variance: float,
        observation_variance: float,
        parent_noise: JaxRealArray,
        gain_noise: JaxRealArray,
    ) -> GainMoments:
        """Return the gain-weighted residual moments of the prediction slope y + intercept.

        The prediction has the given constant variance, and the target observation adds the
        observation variance. The moments integrate out the confounder and both disturbances at
        each instrument draw. The variance residual subtracts the predicted variance from the
        target observation variance plus the squared mean residual, so both moments vanish for a
        calibrated prediction.

        Args:
            slope: The prediction's slope on the parent.
            intercept: The prediction's intercept.
            variance: The prediction's variance.
            observation_variance: The variance of the target's observation.
            parent_noise: The parent instrument draws Ỹ₁.
            gain_noise: The gain instrument draws γ̃, the same shape as `parent_noise`.
        """
        scenario = self.prediction
        slope_residual = scenario.effects[0] - slope
        # δ₁ = d + b U + e, where e collects both disturbances.
        offset = slope_residual * parent_noise - intercept
        confounder_coefficient = (
            slope_residual * scenario.parent_confounding + scenario.target_confounding
        )
        disturbance_variance = scenario.noise**2 * (slope_residual**2 + 1.0)
        gain_mean, confounder_moment, squared_confounder_moment = self._gain_confounder_moments()
        gain = gain_mean + gain_noise
        mean = offset * gain + confounder_coefficient * confounder_moment
        squared_residual = (
            jnp.square(offset) * gain
            + 2.0 * offset * confounder_coefficient * confounder_moment
            + confounder_coefficient**2 * (squared_confounder_moment + gain_noise)
            + disturbance_variance * gain
        )
        return GainMoments(
            mean=mean,
            variance=(observation_variance - variance) * gain + squared_residual,
            gain=gain,
        )

    def _confounded_gain(self, confounder: JaxRealArray) -> JaxRealArray:
        """Return f(U), the part of the gain that the confounder sets."""
        return self.base_gain + self.gain_confounding * jnp.tanh(confounder)

    def _gain_confounder_moments(self) -> tuple[float, float, float]:
        """Return E[f(U)], E[f(U) U], and E[f(U) U²] by Gauss–Hermite quadrature."""
        nodes, weights = np.polynomial.hermite_e.hermegauss(64)
        weights /= weights.sum()
        gain = np.asarray(self._confounded_gain(jnp.asarray(nodes)))
        return (
            float(weights @ gain),
            float(weights @ (gain * nodes)),
            float(weights @ (gain * nodes**2)),
        )


class DirectCreditSample(eqx.Module):
    """One draw of the confounder, the goal's disturbance, the gain instrument, and the gain."""

    confounder: JaxRealArray  # scalar
    goal_noise: JaxRealArray  # scalar
    gain_noise: JaxRealArray  # scalar
    gain: JaxRealArray  # scalar


class DirectCreditScenario(eqx.Module):
    """A goal whose confounded correlation with a controllable feature opposes its causal effect.

    The feature's observation content reveals a standard normal confounder U. The goal is
    G = γ (β x + δ x² / 2) + λ U + η, where x is the feature's emitted value and γ its gain: the
    goal responds to x through the gain, as children receive the gain-scaled observation. The
    causal derivative of the goal with respect to x is γ (β + δ x), and its downward curvature per
    unit of gain is -δ. With β > 0 and λ < 0, an emitter whose observation tracks
    U sees the goal fall as x rises, even though raising x raises the goal.

    The gain is g(U) + γ̃, where g(U) = base + κ tanh(U) and the gain instrument γ̃ is drawn uniformly
    from [-w, w] independently of everything else. The defaults give unit gain.
    """

    causal_effect: float = eqx.field(static=True, default=1.0)  # β
    goal_curvature: float = eqx.field(static=True, default=0.0)  # δ
    goal_confounding: float = eqx.field(static=True, default=-3.0)  # λ
    goal_noise_scale: float = eqx.field(static=True, default=0.5)
    base_gain: float = eqx.field(static=True, default=1.0)
    gain_confounding: float = eqx.field(static=True, default=0.0)  # κ
    gain_noise_width: float = eqx.field(static=True, default=0.0)  # w

    def __check_init__(self) -> None:  # ruff:ignore[bad-dunder-method-name]
        if self.gain_confounding + self.gain_noise_width >= self.base_gain:
            msg = "The gain must stay positive"
            raise ValueError(msg)

    def sample(self, key: KeyArray) -> DirectCreditSample:
        confounder_key, goal_key, gain_key = jr.split(key, 3)
        confounder = jr.normal(confounder_key, ())
        width = self.gain_noise_width
        gain_noise = jr.uniform(gain_key, (), minval=-width, maxval=width)
        return DirectCreditSample(
            confounder=confounder,
            goal_noise=self.goal_noise_scale * jr.normal(goal_key, ()),
            gain_noise=gain_noise,
            gain=self.base_gain + self.gain_confounding * jnp.tanh(confounder) + gain_noise,
        )

    def samples(self, key: KeyArray, examples: int) -> DirectCreditSample:
        """Return independent draws, each field with a leading axis of length `examples`."""
        return jax.vmap(self.sample)(jr.split(key, examples))

    def goal(self, value: JaxRealArray, sample: DirectCreditSample) -> JaxRealArray:
        """Return the goal when the feature takes the given value."""
        return (
            sample.gain * (self.causal_effect * value + 0.5 * self.goal_curvature * value**2)
            + self.goal_confounding * sample.confounder
            + sample.goal_noise
        )


class InheritedCreditSample(eqx.Module):
    """One draw of the context, confounder, parent's noise, goal disturbance, and gain.

    The sample also carries the goal's coefficients, so the goal it defines can change between
    training phases without changing the model. `causal_effect` is the goal's slope at this draw's
    context and unit gain, `goal_curvature` its second derivative, and `goal_level` the terms that
    the child's value leaves unchanged. The goal responds to the child's value through its gain,
    as children receive the gain-scaled observation, so the value's terms scale with the gain.
    """

    context: JaxRealArray  # scalar
    confounder: JaxRealArray  # scalar
    injected_noise: JaxRealArray  # scalar
    goal_noise: JaxRealArray  # scalar
    gain_noise: JaxRealArray  # scalar
    gain: JaxRealArray  # scalar
    causal_effect: JaxRealArray  # scalar
    goal_curvature: JaxRealArray  # scalar
    goal_level: JaxRealArray  # scalar

    def goal(self, value: JaxRealArray) -> JaxRealArray:
        """Return the goal when the child takes the given value."""
        response = self.causal_effect * value + 0.5 * self.goal_curvature * value**2
        return self.gain * response + self.goal_level

    def goal_derivative(self, value: JaxRealArray) -> JaxRealArray:
        """Return the goal's causal derivative with respect to the child's value at that value."""
        return self.gain * (self.causal_effect + self.goal_curvature * value)


class InheritedCreditScenario(eqx.Module):
    """A goal whose confounded correlation with an inherited feature opposes its causal effect.

    A root controllable parent observes a standard normal context C and injects standard normal
    noise ε, so it emits C + ε with instrument ε. A non-controllable child's observation content
    is the parent's value plus a standard normal confounder V, so the child's only experimental
    variation is the parent's noise. The goal is G = γ (β x + δ x² / 2) + λ V + η + c, where x is
    the child's emitted value, γ its gain, and c a constant offset: the goal responds to x through
    the gain, as children receive the gain-scaled observation. The causal derivative of the goal
    with respect to x is γ (β + δ x). The child's substrate, the parent's value less its
    instrument, reveals C but not V. With the default λ = -4, δ = 0, and unit gain, the regression
    slope of the goal on x is about -1/3: C and the noise add variance to x, so a weaker
    confounder than in the direct test would not reverse it.

    Where the context is nonnegative, the slope can change to an upper causal effect, and the
    parent's noise can shrink to an upper noise scale, so that the substrate's upper half sees
    weaker experiments or none. A context scale of zero fixes the substrate. A noise floor f moves
    each noise draw z away from zero to sign(z) (f + |z|), so every squared displacement exceeds f².

    The gain is base + κ tanh(D) + γ̃, where D is the confounder V or the context C, and the gain
    instrument γ̃ is drawn uniformly from [-w, w] independently of everything else. The defaults
    give unit gain.
    """

    causal_effect: float = eqx.field(static=True, default=1.0)  # β
    upper_causal_effect: float | None = eqx.field(static=True, default=None)  # β where C ≥ 0
    goal_curvature: float = eqx.field(static=True, default=0.0)  # δ
    goal_confounding: float = eqx.field(static=True, default=-4.0)  # λ
    goal_noise_scale: float = eqx.field(static=True, default=0.5)
    goal_offset: float = eqx.field(static=True, default=0.0)  # c
    upper_noise_scale: float = eqx.field(static=True, default=1.0)  # parent's noise where C ≥ 0
    context_scale: float = eqx.field(static=True, default=1.0)
    noise_floor: float = eqx.field(static=True, default=0.0)  # f
    base_gain: float = eqx.field(static=True, default=1.0)
    gain_confounding: float = eqx.field(static=True, default=0.0)  # κ
    gain_noise_width: float = eqx.field(static=True, default=0.0)  # w
    gain_reads_context: bool = eqx.field(static=True, default=False)  # D = C, else D = V

    def __check_init__(self) -> None:  # ruff:ignore[bad-dunder-method-name]
        if self.gain_confounding + self.gain_noise_width >= self.base_gain:
            msg = "The gain must stay positive"
            raise ValueError(msg)

    def sample(self, key: KeyArray) -> InheritedCreditSample:
        context_key, confounder_key, noise_key, goal_key, gain_key = jr.split(key, 5)
        context = self.context_scale * jr.normal(context_key, ())
        confounder = jr.normal(confounder_key, ())
        driver = context if self.gain_reads_context else confounder
        width = self.gain_noise_width
        gain_noise = jr.uniform(gain_key, (), minval=-width, maxval=width)
        upper = context >= 0.0
        upper_effect = (
            self.causal_effect if self.upper_causal_effect is None else self.upper_causal_effect
        )
        goal_noise = self.goal_noise_scale * jr.normal(goal_key, ())
        noise = jr.normal(noise_key, ())
        noise = jnp.sign(noise) * (self.noise_floor + jnp.abs(noise))
        return InheritedCreditSample(
            context=context,
            confounder=confounder,
            injected_noise=jnp.where(upper, self.upper_noise_scale, 1.0) * noise,
            goal_noise=goal_noise,
            gain_noise=gain_noise,
            gain=self.base_gain + self.gain_confounding * jnp.tanh(driver) + gain_noise,
            causal_effect=jnp.where(upper, upper_effect, self.causal_effect),
            goal_curvature=jnp.asarray(self.goal_curvature),
            goal_level=self.goal_confounding * confounder + goal_noise + self.goal_offset,
        )

    def samples(self, key: KeyArray, examples: int) -> InheritedCreditSample:
        """Return independent draws, each field with a leading axis of length `examples`."""
        return jax.vmap(self.sample)(jr.split(key, examples))

    def gain_weighted_content_mean(self) -> float:
        """Return the gain-weighted mean of the child's content, E[γ (C + ε + V)] / E[γ].

        Only κ tanh(D) correlates with the content, so the mean is κ E[D tanh(D)] / base for a
        standard normal D, computed by Gauss–Hermite quadrature.
        """
        nodes, weights = np.polynomial.hermite_e.hermegauss(64)
        weights /= weights.sum()
        return float(self.gain_confounding * (weights @ (nodes * np.tanh(nodes))) / self.base_gain)


class SharedParameterScenario(eqx.Module):
    """Emissions whose raw means reuse one weight with opposite signs, and a goal that sums them.

    Each episode emits once per step from one observation map. The observation content reveals the
    step's sign s_t, so an affine map with weight θ and zero bias emits x_t = θ s_t + x̃_t, where
    x̃_t is the step's injected noise. The goal G = Σ_t w_t x_t arrives after every emission and
    credits each of them. Its derivative with respect to θ is Σ_t w_t s_t. With the default signs
    1 and -1 and goal weights 2 and 1, that is 1, while a bias that every step shares has
    derivative 3.

    When `step_in_substrate`, the predictor's observation reveals the step's sign too, so the goal
    moment map can tell the steps apart. Otherwise the predictor is absent.
    """

    step_signs: tuple[float, ...] = eqx.field(static=True, default=(1.0, -1.0))
    goal_weights: tuple[float, ...] = eqx.field(static=True, default=(2.0, 1.0))
    step_in_substrate: bool = eqx.field(static=True, default=True)

    def __check_init__(self) -> None:  # ruff:ignore[bad-dunder-method-name]
        if len(self.goal_weights) != len(self.step_signs):
            msg = "The goal needs one weight per step"
            raise ValueError(msg)

    @property
    def steps(self) -> int:
        return len(self.step_signs)

    def goal(self, values: JaxRealArray) -> JaxRealArray:
        """Return the goal for the values emitted at each step, given along the last axis."""
        return jnp.vecdot(jnp.asarray(self.goal_weights), values)

    def causal_effect(self) -> float:
        """Return the goal's derivative with respect to the shared weight."""
        return float(np.vecdot(np.asarray(self.goal_weights), np.asarray(self.step_signs)))


class NoiseGenerationScenario(eqx.Module):
    """A controllable feature's fixed context: its parents' instrument, desired variance, and gain.

    The predictor instrument is the parents' experimental displacement, which an identity
    instrument map carries into the inherited instrument's mean μ̃_inh. A constant desired variance
    map sets V_desired. The emitter then tops up the local variance to max(0, V_desired - μ̃²_inh).
    The gain scales the outgoing message's evidence after the noise.
    """

    predictor_instrument: float = eqx.field(static=True, default=0.0)
    desired_variance: float = eqx.field(static=True, default=1.0)
    gain: float = eqx.field(static=True, default=0.5)


class MarkovRewardSample(eqx.Module):
    """One trajectory of a Markov reward process: its states and the reward on arriving at each.

    The first state is drawn from the stationary distribution, so its arrival reward is drawn as
    if the chain had arrived there too.
    """

    states: JaxArray  # (steps + 1,), integer
    rewards: JaxRealArray  # (steps + 1,)


class MarkovRewardScenario(eqx.Module):
    """A Markov reward process whose return moments are known.

    The chain moves from state s to s' with probability P(s, s') and, on arriving at s', pays the
    reward R(s') + σ(s') ξ for a standard normal ξ. The return from s is Y(s) = r' + γ Y(s'), whose
    mean V and variance M solve the Bellman equations

        V(s) = Σ_s' P(s, s') (R(s') + γ V(s')),
        M(s) = Σ_s' P(s, s') (σ(s')² + (R(s') + γ V(s') - V(s))² + γ² M(s')).

    The defaults give the states different return means and variances.
    """

    transitions: tuple[tuple[float, ...], ...] = eqx.field(
        static=True,
        default=(
            (0.0, 0.5, 0.5, 0.0),
            (0.2, 0.0, 0.0, 0.8),
            (0.0, 0.0, 0.5, 0.5),
            (1.0, 0.0, 0.0, 0.0),
        ),
    )
    reward_means: tuple[float, ...] = eqx.field(static=True, default=(0.0, 1.0, 0.0, -1.0))
    reward_scales: tuple[float, ...] = eqx.field(static=True, default=(0.0, 0.0, 1.0, 0.5))
    discount: float = eqx.field(static=True, default=0.8)
    steps: int = eqx.field(static=True, default=16)

    def __check_init__(self) -> None:  # ruff:ignore[bad-dunder-method-name]
        transitions = np.asarray(self.transitions)
        states = len(self.reward_means)
        if transitions.shape != (states, states) or len(self.reward_scales) != states:
            msg = "The transitions, reward means, and reward scales must cover the same states"
            raise ValueError(msg)
        if np.any(transitions < 0) or not np.allclose(transitions.sum(axis=1), 1.0):
            msg = "Each row of the transitions must be a probability distribution"
            raise ValueError(msg)
        if not 0.0 <= self.discount < 1.0:
            msg = "The discount must lie in [0, 1)"
            raise ValueError(msg)

    @property
    def states(self) -> int:
        return len(self.reward_means)

    def stationary_distribution(self) -> np.ndarray:
        """Return the distribution that the transitions leave unchanged."""
        transitions = np.asarray(self.transitions)
        values, vectors = np.linalg.eig(transitions.T)
        vector = np.real(vectors[:, np.argmin(np.abs(values - 1.0))])
        return vector / vector.sum()

    def return_means(self) -> np.ndarray:
        """Return V, the expected return from each state."""
        transitions = np.asarray(self.transitions)
        expected_reward = transitions @ np.asarray(self.reward_means)
        return np.linalg.solve(np.eye(self.states) - self.discount * transitions, expected_reward)

    def penalized_variances(self, uncertainty_weight: float) -> np.ndarray:
        """Return the predicted variances that the TD fit settles at under an uncertainty loss.

        At state s, with the predicted mean at V, the bootstrap target's expected second moment
        about the prediction is S(s) = Σ_s' P(s, s') (σ(s')² + (R(s') + γ V(s') - V(s))² + γ² v(s'))
        for predicted variances v. Minimizing the expected cross-entropy plus λ v(s) over v(s)
        gives 1 / (2 v) - S / (2 v²) + λ = 0, so v = (√(1 + 8 λ S) - 1) / (4 λ), which is S when
        λ = 0. Iterating this map converges because it contracts by at most γ². With λ = 0, the
        fixed point is the return variance M.
        """
        transitions = np.asarray(self.transitions)
        means = self.return_means()
        reward_means = np.asarray(self.reward_means)
        deviation = reward_means + self.discount * means - means[:, np.newaxis]
        immediate = transitions @ np.square(self.reward_scales) + np.sum(
            transitions * np.square(deviation), axis=1
        )
        variances = np.zeros(self.states)
        for _ in range(10_000):
            second_moment = immediate + self.discount**2 * (transitions @ variances)
            if uncertainty_weight == 0.0:
                updated = second_moment
            else:
                updated = (np.sqrt(1.0 + 8.0 * uncertainty_weight * second_moment) - 1.0) / (
                    4.0 * uncertainty_weight
                )
            if np.allclose(updated, variances, rtol=0.0, atol=1e-14):
                break
            variances = updated
        return variances

    def return_variances(self) -> np.ndarray:
        """Return M, the variance of the return from each state."""
        return self.penalized_variances(0.0)

    def sample(self, key: KeyArray) -> MarkovRewardSample:
        start_key, move_key, reward_key = jr.split(key, 3)
        start = jr.choice(start_key, self.states, p=jnp.asarray(self.stationary_distribution()))
        log_transitions = jnp.log(jnp.asarray(self.transitions))

        def move(state: JaxArray, move_key: KeyArray) -> tuple[JaxArray, JaxArray]:
            following = jr.categorical(move_key, log_transitions[state])
            return following, following

        _, following = jax.lax.scan(move, start, jr.split(move_key, self.steps))
        states = jnp.concatenate([start[jnp.newaxis], following])
        noise = jr.normal(reward_key, states.shape)
        rewards = (
            jnp.asarray(self.reward_means)[states] + jnp.asarray(self.reward_scales)[states] * noise
        )
        return MarkovRewardSample(states=states, rewards=rewards)

    def samples(self, key: KeyArray, examples: int) -> MarkovRewardSample:
        """Return independent trajectories, each field with a leading axis of length `examples`."""
        return jax.vmap(self.sample)(jr.split(key, examples))


class ConfoundedRewardSample(eqx.Module):
    """One trajectory of a prospect, its injected noise, the hidden confounder, and the reward.

    Each reward arrives one step after the prospect it pays for, so the first reward pays for a
    prospect emitted before the trajectory starts.
    """

    injected_noise: JaxRealArray  # (steps + 1,)
    confounder: JaxRealArray  # (steps + 1,)
    prospects: JaxRealArray  # (steps + 1,)
    rewards: JaxRealArray  # (steps + 1,)


class ConfoundedRewardScenario(eqx.Module):
    """A prospect whose correlation with reward a persistent hidden variable confounds.

    At each step, the prospect is P_t = ε_t + U_t + σ η_t, where ε_t is its standard normal
    injected noise and the hidden U_t is a stationary AR(1) process with unit variance and
    autocorrelation ρ. The reward that arrives on the next step is r_{t+1} = β P_t + λ U_t + σ ζ_t.
    Setting P_t by intervention changes only r_{t+1}, so the causal value of a prospect p is β p,
    up to a constant. The confounder enters the prospect and the reward, and through its
    persistence also later prospects and rewards. The defaults reuse the effect, confounding, and
    noise of the causal-mean test.
    """

    effect: float = eqx.field(static=True, default=1.5)  # β
    confounding: float = eqx.field(static=True, default=-2.0)  # λ
    persistence: float = eqx.field(static=True, default=0.5)  # ρ
    noise: float = eqx.field(static=True, default=0.5)  # σ
    discount: float = eqx.field(static=True, default=0.5)  # γ
    steps: int = eqx.field(static=True, default=16)

    def __check_init__(self) -> None:  # ruff:ignore[bad-dunder-method-name]
        if not -1.0 < self.persistence < 1.0:
            msg = "The confounder's persistence must lie in (-1, 1)"
            raise ValueError(msg)
        if not 0.0 <= self.discount < 1.0:
            msg = "The discount must lie in [0, 1)"
            raise ValueError(msg)

    def prospect_variance(self) -> float:
        return 2.0 + self.noise**2

    def td_fixed_point_slope(self) -> float:
        """Return the slope at which linear TD settles without purification.

        Every variable has mean zero, so the intercept settles at zero. The slope b solves
        E[P_t (r_{t+1} + γ b P_{t+1} - b P_t)] = 0, where E[P_t r_{t+1}] = β Var(P) + λ and the
        prospects' autocovariance is ρ, through the confounder. With γ = 0, this is the slope of
        ordinary least squares.
        """
        variance = self.prospect_variance()
        return (self.effect * variance + self.confounding) / (
            variance - self.discount * self.persistence
        )

    def sample(self, key: KeyArray) -> ConfoundedRewardSample:
        noise_key, start_key, innovation_key, prospect_key, reward_key = jr.split(key, 5)
        length = self.steps + 2
        innovation_scale = math.sqrt(1.0 - self.persistence**2)

        def advance(confounder: JaxRealArray, innovation: JaxRealArray) -> tuple[Any, Any]:
            following = self.persistence * confounder + innovation_scale * innovation
            return following, following

        start = jr.normal(start_key, ())
        _, following = jax.lax.scan(advance, start, jr.normal(innovation_key, (length - 1,)))
        confounder = jnp.concatenate([start[jnp.newaxis], following])
        injected_noise = jr.normal(noise_key, (length,))
        prospects = injected_noise + confounder + self.noise * jr.normal(prospect_key, (length,))
        rewards = (
            self.effect * prospects[:-1]
            + self.confounding * confounder[:-1]
            + self.noise * jr.normal(reward_key, (length - 1,))
        )
        return ConfoundedRewardSample(
            injected_noise=injected_noise[1:],
            confounder=confounder[1:],
            prospects=prospects[1:],
            rewards=rewards,
        )

    def samples(self, key: KeyArray, examples: int) -> ConfoundedRewardSample:
        """Return independent trajectories, each field with a leading axis of length `examples`."""
        return jax.vmap(self.sample)(jr.split(key, examples))
