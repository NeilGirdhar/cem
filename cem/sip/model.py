"""Expose a SIP agent through the shared model and optimizer interfaces."""

from collections.abc import Mapping
from typing import override

import equinox as eqx
from efax import NormalNP
from jax import tree
from tjax import RngStream
from tjax.gradient import Adam, ChainedGradientTransformation, KeepParamsNonnegative

from cem.framework.graph import (
    DisGradientTransformation,
    FixedParameter,
    LearnableParameter,
    Model,
    ModelResult,
    NodeConfiguration,
    ParameterType,
)
from cem.framework.problem.data_source import ProblemObservation
from cem.sip.parameters import WitnessMultiplierParameter, meta_gradient_transformations
from cem.sip.sip_agent import SIPAgent


class SIPObservation(ProblemObservation):
    """The environment evidence and reward supplied to a SIP agent."""

    observation: NormalNP
    reward: NormalNP


class SIPActionConfiguration(NodeConfiguration):
    """The action evidence produced by the agent."""

    action: NormalNP


def adam_gradient_transformations(
    learning_rate: float, meta_learning_rate: float
) -> DisGradientTransformation:
    """Apply Adam to every learnable parameter except metaparameters.

    Witness multipliers are projected onto the nonnegative reals after each Adam step.
    Metaparameters take SGD at the meta learning rate (see `meta_gradient_transformations`).
    """
    return DisGradientTransformation(
        [
            (ParameterType(FixedParameter), None),
            *meta_gradient_transformations(meta_learning_rate),
            (
                ParameterType(WitnessMultiplierParameter),
                ChainedGradientTransformation[Model](
                    [Adam[Model](learning_rate), KeepParamsNonnegative[Model]()]
                ),
            ),
            (ParameterType(LearnableParameter), Adam[Model](learning_rate)),
        ]
    )


class SIPModel(Model):
    """Adapt an agent and its recurrent state to the shared training loop."""

    agent: SIPAgent
    initial_agent_state: FixedParameter[eqx.nn.State]

    @classmethod
    def create(cls, agent: SIPAgent) -> SIPModel:
        agent, state = eqx.nn.make_with_state(lambda: agent)()
        return SIPModel(agent, FixedParameter(state))

    def gradient_transformations(self) -> DisGradientTransformation:
        """Route the agent's parameters at the learning rates its settings chose.

        See `adam_gradient_transformations`.
        """
        return adam_gradient_transformations(
            self.agent.learning_rate, self.agent.meta_learning_rate
        )

    @override
    def initial_state(self) -> eqx.nn.State:
        # Return a copy: `eqx.nn.State.set` invalidates the state it is called on, so stepping the
        # stored initial state would break every later episode.
        return tree.map(lambda value: value, self.initial_agent_state.value)

    @override
    def infer(
        self,
        observation: object,
        state: object,
        *,
        streams: Mapping[str, RngStream],
        inference: bool,
    ) -> ModelResult:
        assert isinstance(observation, SIPObservation)
        assert isinstance(state, eqx.nn.State)
        state, outputs = self.agent.step(
            state,
            streams["inference"].key(),
            observation=observation.observation,
            environment_reward_observation=observation.reward,
            streams=streams,
            inference=inference,
        )
        return ModelResult(
            configurations=frozendict({"action": SIPActionConfiguration(outputs.action)}),
            state=state,
            loss=outputs.loss,
        )
