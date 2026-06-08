"""Smoke test: two-pass ICL returns a probability in [0,1]."""
import yaml, pathlib
import torch
from src.model_loader import VLMWithVisionHook, perturbation_paused
from src.data import load_images
from src.perturbations import orthogonal_rotation
from src.probes import (
    yes_no_probability_icl_twopass, describe_image_clean,
)

cfg = yaml.safe_load(pathlib.Path("configs/default.yaml").read_text())
vlm = VLMWithVisionHook(cfg["model"]["name"])
imgs = load_images(n=4, size=tuple(cfg["data"]["image_size"]))

with perturbation_paused(vlm):
    desc0 = describe_image_clean(vlm, imgs[0][1])
    desc1 = describe_image_clean(vlm, imgs[1][1])
print("desc0:", desc0)
print("desc1:", desc1)

# Vision hidden dim is 3584 for Qwen2.5-VL-7B
fn = orthogonal_rotation(dim=3584, seed=1, device=vlm.model.device, dtype=torch.bfloat16)
vlm.set_perturbation(fn)
fewshot_descriptors = [("yes", desc0), ("no", desc1)]
p = yes_no_probability_icl_twopass(
    vlm, imgs[2][1], fewshot_descriptors,
    cfg["probes"]["direct"]["system_prompt"], cfg["probes"]["icl"]["user_prompt"])
print(f"p_yes (perturbed query, two-pass ICL) = {p:.4f}")
vlm.clear_perturbation()
assert 0.0 <= p <= 1.0
print("OK")
