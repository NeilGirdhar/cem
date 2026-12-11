"""SIP intention coupling: top-down stack of intention features."""

from collections.abc import Mapping, Sequence

import equinox as eqx
import jax.random as jr
from efax import NormalNP, parameter_concat
from tjax import JaxRealArray, KeyArray, RngStream

from cem.sip.explanatory_coupling import ExplanatoryCoupling
from cem.sip.features import IntentionFeature, SIPFeatureOutputs, SIPFeatureSizes
from cem.sip.messages import InstrumentedMessage
from cem.sip.settings import MismatchSettings


class Intentions(ExplanatoryCoupling):
    """Turn abstract intentions into concrete actions through a top-down feature stack.

    See `intention-coupling` in the thesis.
    """

    features: tuple[IntentionFeature, ...]

    @classmethod
    def create(
        cls,
        sizes: Sequence[int],
        *,
        readout_features: Sequence[int],
        mismatch_settings: MismatchSettings,
        causal_gain: float,
        streams: Mapping[str, RngStream],
    ) -> Intentions:
        """Build a top-down intention stack from per-layer sizes.

        List sizes and readout widths from the bottom action layer to the top.
        Each layer's predictor width is the width of the layer directly below it.
        The action layer has zero predictor inputs.
        """
        if len(sizes) == 0:
            msg = "sizes must be non-empty"
            raise ValueError(msg)
        if len(readout_features) != len(sizes):
            msg = "readout_features must have the same length as sizes"
            raise ValueError(msg)
        features: list[IntentionFeature] = []
        top_index = len(sizes) - 1
        for i, n in enumerate(sizes):
            content_features = readout_features[i]
            if i < top_index:
                content_features += 2 * sizes[i + 1]
            feature_sizes = SIPFeatureSizes(
                observation_content=content_features,
                predictor=sizes[i - 1] if i > 0 else 0,
                gain=0,
            )
            features.append(
                IntentionFeature.create(
                    n,
                    feature_sizes,
                    controllable=True,
                    mismatch_settings=mismatch_settings,
                    causal_gain=causal_gain,
                    streams=streams,
                )
            )
        return Intentions(features=tuple(features))

    def infer(
        self,
        state: eqx.nn.State,
        key: KeyArray,
        *,
        readouts: Sequence[NormalNP],
        reward: JaxRealArray,
        curiosity: JaxRealArray,
        tracking: JaxRealArray,
        streams: Mapping[str, RngStream],
        inference: bool,
    ) -> tuple[eqx.nn.State, tuple[SIPFeatureOutputs, ...]]:
        """Run top-down inference across the stack.

        Each layer receives its current readout and any mismatch from the layer above.
        The previous message from the layer below predicts its observation.
        Supply the scalar advantage for each reward source. Every layer receives all three.
        Outputs are ordered bottom first, with the action in the bottom layer's observation.
        """
        n_layers = len(self.features)
        if len(readouts) != n_layers:
            msg = "readouts must have one entry per layer"
            raise ValueError(msg)
        keys = jr.split(key, n_layers)
        top_down_outputs: list[SIPFeatureOutputs] = []
        for i in reversed(range(n_layers)):
            content = (
                readouts[i]
                if not top_down_outputs
                else parameter_concat([readouts[i], top_down_outputs[-1].observation_mismatch])
            )
            state, outputs = self.features[i].step(
                state,
                keys[i],
                observation_content=content,
                predictor=self._predictor_for(state, i),
                gain=None,
                reward=reward,
                curiosity=curiosity,
                tracking=tracking,
                streams=streams,
                inference=inference,
            )
            top_down_outputs.append(outputs)
        return state, tuple(reversed(top_down_outputs))

    def _predictor_for(
        self,
        state: eqx.nn.State,
        layer: int,
    ) -> InstrumentedMessage:
        """Use the message from the layer directly below as the predictor.

        Top-down inference reads that layer's state before advancing it.
        The bottom layer uses an empty message.
        """
        if layer == 0:
            return InstrumentedMessage.initial(0)
        return state.get(self.features[layer - 1].last_message_index)
