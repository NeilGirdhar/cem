"""Types for the values logged to Weights & Biases."""

from tjax import JaxArray
from wandb import Image

type _WandBLeaves = str | int | float | bool | JaxArray | Image | None
type _WandBNodes = _WandBLeaves | tuple[_WandBNodes, ...] | list[_WandBNodes] | "WandBDict"
type WandBDict = dict[str, _WandBNodes]
