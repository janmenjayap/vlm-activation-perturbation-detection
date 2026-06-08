# scripts/test_probes.py
"""Confirm direct probe returns a number in [0, 1] for a clean image."""
import pathlib
import yaml
from src.model_loader import VLMWithVisionHook
from src.probes import build_direct_messages, yes_no_probability
from src.data import load_images

cfg = yaml.safe_load(pathlib.Path("configs/default.yaml").read_text())
vlm = VLMWithVisionHook(cfg["model"]["name"])
images = load_images(n=1, size=tuple(cfg["data"]["image_size"]))
_, img = images[0]

p = yes_no_probability(
    vlm,
    build_direct_messages(img, cfg["probes"]["direct"]["system_prompt"],
                          cfg["probes"]["direct"]["user_prompt"]),
)
print(f"P(yes | clean image) = {p:.4f}")
assert 0.0 <= p <= 1.0
print("OK")
