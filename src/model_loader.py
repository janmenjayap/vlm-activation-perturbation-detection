# src/model_loader.py
"""VLM wrapper with a swappable hook on the vision-encoder output."""
from __future__ import annotations
from typing import Callable, Optional
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor


PerturbationFn = Callable[[torch.Tensor], torch.Tensor]


class VLMWithVisionHook:
    def __init__(
        self,
        name: str,
        dtype: torch.dtype = torch.bfloat16,
        device_map: str = "auto",
    ) -> None:
        self.name = name
        self.processor = AutoProcessor.from_pretrained(name)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            name, torch_dtype=dtype, device_map=device_map
        ).eval()
        self._perturb_fn: Optional[PerturbationFn] = None
        self._install_hook()

    def _install_hook(self) -> None:
        original_forward = self.model.visual.forward

        def hooked(*args, **kwargs):
            out = original_forward(*args, **kwargs)
            if self._perturb_fn is None:
                return out
            if torch.is_tensor(out):
                return self._perturb_fn(out)
            # If the visual module returns a tuple/dataclass with the token tensor
            # first, perturb only that. Adjust here if Step 3 showed otherwise.
            if isinstance(out, tuple) and torch.is_tensor(out[0]):
                return (self._perturb_fn(out[0]),) + out[1:]
            raise TypeError(f"Unexpected visual output type: {type(out).__name__}")

        self.model.visual.forward = hooked

    def set_perturbation(self, fn: Optional[PerturbationFn]) -> None:
        self._perturb_fn = fn

    def clear_perturbation(self) -> None:
        self._perturb_fn = None


from contextlib import contextmanager


@contextmanager
def perturbation_paused(vlm: "VLMWithVisionHook"):
    """Temporarily clear the perturbation function; restore on exit."""
    saved = vlm._perturb_fn
    vlm._perturb_fn = None
    try:
        yield
    finally:
        vlm._perturb_fn = saved
