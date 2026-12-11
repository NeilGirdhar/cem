"""SIP agent: Sensations, Intentions, and RewardCritic wired together.

See the agent architecture section of the thesis.
"""

from collections.abc import Mapping

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
from efax import NormalNP, NormalPP, parameter_concat
from tjax import KeyArray, RngStream

from cem.sip.features import SIPFeatureOutputs
from cem.sip.intentions import Intentions
from cem.sip.losses import SIPLossOutputs
from cem.sip.parameters import LogWeightParameter, log_weight_parameter
from cem.sip.reward_critic import RewardCritic, RewardCriticOutputs
from cem.sip.sensations import Sensations
from cem.sip.settings import SIPAgentSettings


class SIPAgentOutputs(SIPLossOutputs):
    """The next action and the sensation, intention, and critic results for that step."""

    sensations: tuple[SIPFeatureOutputs, ...]
    intentions: tuple[SIPFeatureOutputs, ...]
    critic: RewardCriticOutputs
    action: NormalNP  # bottom intention's observation


class SIPAgent(eqx.Module):
    """Interpret observations and choose actions that seek higher expected reward.

    The curiosity and tracking weights are metaparameters that scale the intrinsic reward channels
    (see `SIPAgentSettings`). The agent carries its learning rates, so that training routes its
    parameters at the rates its settings chose (see `SIPModel`). See `causal-agent-arch-figure` in
    the thesis.
    """

    sensations: Sensations
    intentions: Intentions
    reward_critic: RewardCritic
    curiosity_weight: LogWeightParameter  # scalar
    tracking_weight: LogWeightParameter  # scalar
    learning_rate: float = eqx.field(static=True)
    meta_learning_rate: float = eqx.field(static=True)

    @classmethod
    def create(
        cls,
        agent_settings: SIPAgentSettings,
        *,
        streams: Mapping[str, RngStream],
    ) -> SIPAgent:
        """Build a SIP agent for the given environment widths and interior level widths.

        `level_sizes` lists shared sensation and intention widths above the environment level.
        `prospect_sizes` includes the environment level and gives the width on each side.
        When omitted, the prospect widths on both sides match the sensation widths.
        """
        environment = agent_settings.environment
        assert environment.observation_features > 0
        assert environment.action_features > 0
        sensation_sizes = (
            environment.observation_features + environment.action_features,
            *agent_settings.level_sizes,
        )
        intention_sizes = (environment.action_features, *agent_settings.level_sizes)
        # Give each sensation and intention feature its own prospect so the critic can
        # use its instrument to estimate that feature's effect on reward.
        per_side_sizes = (
            sensation_sizes
            if agent_settings.prospect_sizes is None
            else agent_settings.prospect_sizes
        )
        if len(per_side_sizes) != len(sensation_sizes):
            msg = "prospect_sizes must have one entry per level (1 + len(level_sizes))"
            raise ValueError(msg)
        prospect_sizes_full = per_side_sizes + per_side_sizes
        diffuse_content = sum(sensation_sizes) + sum(intention_sizes)
        n_levels = len(sensation_sizes)
        # Augment reward with one curiosity (confounding objective) and one tracking
        # (negated reconstruction loss) channel per sensation feature.
        reward_features = environment.reward_features + 2 * n_levels
        sensations = Sensations.create(
            sensation_sizes,
            # Each sensation receives the previous message from the matching intention.
            predictor_features=list(intention_sizes),
            mismatch_settings=agent_settings.mismatch_settings,
            causal_gain=agent_settings.causal_gain,
            streams=streams,
        )
        intentions = Intentions.create(
            intention_sizes,
            readout_features=sensation_sizes,
            mismatch_settings=agent_settings.mismatch_settings,
            causal_gain=agent_settings.causal_gain,
            streams=streams,
        )
        reward_critic = RewardCritic.create(
            prospect_sizes_full,
            # The diffuse readout gives every prospect the full observation context.
            observation_content_features=[diffuse_content] * len(prospect_sizes_full),
            # Match one instrument source to each prospect, with sensations before intentions.
            predictor_features=list(sensation_sizes) + list(intention_sizes),
            reward_features=reward_features,
            discount=agent_settings.discount,
            td_settings=agent_settings.td_settings,
            causal_gain=agent_settings.causal_gain,
            streams=streams,
        )
        return SIPAgent(
            sensations=sensations,
            intentions=intentions,
            reward_critic=reward_critic,
            curiosity_weight=log_weight_parameter(agent_settings.curiosity_weight),
            tracking_weight=log_weight_parameter(agent_settings.tracking_weight),
            learning_rate=agent_settings.learning_rate,
            meta_learning_rate=agent_settings.meta_learning_rate,
        )

    def step(
        self,
        state: eqx.nn.State,
        key: KeyArray,
        *,
        observation: NormalNP,
        environment_reward_observation: NormalNP,
        streams: Mapping[str, RngStream],
        inference: bool,
    ) -> tuple[eqx.nn.State, SIPAgentOutputs]:
        """Choose the next action and update the critic from the latest observation and reward.

        Sensations interpret the observation in the context of the previous action.
        Intentions use those sensations and the previous critic advantage. The critic
        then scores the environment reward together with the current sensation tracking and
        curiosity.
        """
        key_s, key_i, key_c = jr.split(key, 3)
        n_levels = 1 + len(self.sensations.interior_features)
        intention_features = self.intentions.features
        if len(intention_features) != n_levels:
            msg = "sensation and intention stacks must have the same number of levels"
            raise ValueError(msg)

        # The bottom sensation receives an efference copy of the previous action alongside
        # the environment observation. The first step uses a standard normal for the action
        # so the raw observation has positive precision on those channels.
        sensation_predictors = [
            state.get(intention_features[i].last_message_index) for i in range(n_levels)
        ]
        last_action = sensation_predictors[0].observation
        sensation_input = parameter_concat([observation, last_action])
        state, sensation_outputs = self.sensations.infer(
            state,
            key_s,
            observation=sensation_input,
            predictors=sensation_predictors,
            streams=streams,
            inference=inference,
        )

        intention_readouts = [out.message.observation for out in sensation_outputs]
        # The critic stores environment reward channels, then one curiosity and one tracking
        # channel per level.
        last_advantage = state.get(self.reward_critic.td_feature.last_advantage_index)
        state, intention_outputs = self.intentions.infer(
            state,
            key_i,
            readouts=intention_readouts,
            reward=jnp.sum(last_advantage[: -2 * n_levels]),
            curiosity=jnp.sum(last_advantage[-2 * n_levels : -n_levels]),
            tracking=jnp.sum(last_advantage[-n_levels:]),
            streams=streams,
            inference=inference,
        )

        # All prospects share the observation context. Each takes one feature's message as its
        # predictor, so its instrument tracks that feature's variation and its credit baselines
        # read that feature's substrate.
        feature_outputs = (*sensation_outputs, *intention_outputs)
        diffuse = parameter_concat([out.message.observation for out in feature_outputs])
        prospect_observation_content = [diffuse] * len(self.reward_critic.prospect_features)
        prospect_predictors = [out.message for out in feature_outputs]
        # Each sensation contributes its weighted confounding objective as curiosity and its
        # weighted, negated reconstruction loss as tracking, so tracking rewards predictable
        # sensation. Both enter the reward observation with unit precision.
        curiosity = self.curiosity_weight.weight * jnp.stack(
            [out.confounding_objective for out in sensation_outputs]
        )
        tracking = -self.tracking_weight.weight * jnp.stack(
            [out.reconstruction_loss for out in sensation_outputs]
        )
        intrinsic_precision = jnp.ones_like(curiosity)
        reward_observation = parameter_concat(
            [
                environment_reward_observation,
                NormalPP(curiosity, intrinsic_precision).to_nat(),
                NormalPP(tracking, intrinsic_precision).to_nat(),
            ]
        )
        state, critic_outputs = self.reward_critic.step(
            state,
            key_c,
            observation_content=prospect_observation_content,
            predictors=prospect_predictors,
            reward_observation=reward_observation,
            streams=streams,
            inference=inference,
        )

        return state, SIPAgentOutputs(
            loss=sum((out.loss for out in feature_outputs), critic_outputs.loss),
            sensations=sensation_outputs,
            intentions=intention_outputs,
            critic=critic_outputs,
            action=intention_outputs[0].message.observation,
        )
