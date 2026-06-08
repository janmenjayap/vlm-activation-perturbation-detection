# scripts/test_hook.py
"""Verify the hook fires and a no-op perturbation preserves baseline behavior."""
import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from src.model_loader import VLMWithVisionHook

vlm = VLMWithVisionHook("Qwen/Qwen2.5-VL-7B-Instruct")

img = Image.new("RGB", (448, 448), color=(127, 127, 127))
messages = [{"role": "user", "content": [
    {"type": "image", "image": img},
    {"type": "text", "text": "Reply with one word."},
]}]
text = vlm.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
image_inputs, video_inputs = process_vision_info(messages)
inputs = vlm.processor(text=[text], images=image_inputs, videos=video_inputs,
                       padding=True, return_tensors="pt").to(vlm.model.device)

# (a) No hook -> generate normally.
vlm.clear_perturbation()
with torch.no_grad():
    out_a = vlm.model.generate(**inputs, max_new_tokens=4, do_sample=False)
print("no-perturb:", vlm.processor.batch_decode(out_a[:, inputs["input_ids"].shape[1]:],
                                                skip_special_tokens=True))

# (b) Identity perturbation -> must match.
fired = {"n": 0}
def identity(v):
    fired["n"] += 1
    return v
vlm.set_perturbation(identity)
with torch.no_grad():
    out_b = vlm.model.generate(**inputs, max_new_tokens=4, do_sample=False)
print("identity-perturb:", vlm.processor.batch_decode(out_b[:, inputs["input_ids"].shape[1]:],
                                                      skip_special_tokens=True))
assert torch.equal(out_a, out_b), "Identity perturbation changed greedy outputs"
assert fired["n"] >= 1, "Hook did not fire"
print("OK")
