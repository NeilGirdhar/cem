"""A reward feature's TD-error circuit that the TD experiments step through whole trajectories."""

from collections.abc import Mapping

import equinox as eqx
from efax import NormalNP
from jax import tree
from tjax import JaxRealArray, RngStream

from cem.framework.graph import FixedParameter, Model
from cem.npn.gaussian import GaussianNeuralProjection
from cem.sip.messages import InstrumentedMessage
from cem.sip.parameters import LogWeightParameter, MetaParameter
from cem.sip.td_error import TDError, TDErrorOutputs
from cem.sip.witness import Witnesses


class TDTrajectoryModel(Model):
    """A reward feature's TD-error circuit, stored as its maps, settings, and metaparameters.

    Each example is one trajectory, which a freshly assembled circuit steps through. The model
    stores the parts rather than the circuit because the framework requires every array in a model
    to be a parameter, and the circuit's state index holds its initial predictor as plain arrays.
    """

    prediction_map: GaussianNeuralProjection
    witnesses: Witnesses
    discount: FixedParameter[JaxRealArray]
    uncertainty_weight: MetaParameter
    variance_scale: LogWeightParameter
    fixed_uncertainty_weight: bool = eqx.field(static=True)

    def td_error(self) -> TDError:
        """Assemble the TD-error circuit, starting from the initial feature state."""
        return TDError(
            prediction_map=self.prediction_map,
            witnesses=self.witnesses,
            discount=self.discount,
            uncertainty_weight=self.uncertainty_weight,
            variance_scale=self.variance_scale,
            last_predictor_index=eqx.nn.StateIndex(
                InstrumentedMessage.initial(self.prediction_map.in_features)
            ),
            fixed_uncertainty_weight=self.fixed_uncertainty_weight,
        )

    def step_through(
        self,
        predictor: InstrumentedMessage,
        reward: NormalNP,
        *,
        streams: Mapping[str, RngStream],
        inference: bool,
    ) -> list[TDErrorOutputs]:
        """Step a fresh circuit through a trajectory and return its outputs after the first step.

        The predictor and reward have a leading step axis. The first step's delayed prediction
        reads the initial feature state rather than the trajectory, so its outputs are dropped.
        """
        td_error = self.td_error()
        state = eqx.nn.State(td_error)
        outputs = []
        for step in range(reward.mean_times_precision.shape[0]):
            step_predictor, step_reward = tree.map(
                lambda leaf, step=step: leaf[step], (predictor, reward)
            )
            state, step_outputs = td_error.step(
                state,
                reward_observation=step_reward,
                predictor=step_predictor,
                streams=streams,
                inference=inference,
            )
            if step > 0:
                outputs.append(step_outputs)
        return outputs
