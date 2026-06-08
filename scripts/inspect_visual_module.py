# scripts/inspect_visual_module.py
"""Print the structure of Qwen2.5-VL's visual branch and the shape of the vision-token tensor it returns."""
import torch
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

NAME = "Qwen/Qwen2.5-VL-7B-Instruct"
processor = AutoProcessor.from_pretrained(NAME)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    NAME, torch_dtype=torch.bfloat16, device_map="auto"
).eval()

print("model.visual type:", type(model.visual).__name__)
print("model.visual top-level modules:")
for name, _ in model.visual.named_children():
    print(" ", name)

img = Image.new("RGB", (448, 448), color=(127, 127, 127))
messages = [{"role": "user", "content": [
    {"type": "image", "image": img},
    {"type": "text", "text": "Describe."},
]}]
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
image_inputs, video_inputs = process_vision_info(messages)
inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                   padding=True, return_tensors="pt").to(model.device)

captured = {}
def hook(_mod, _inp, out):
    captured["out"] = out
    captured["type"] = type(out).__name__
h = model.visual.register_forward_hook(hook)
with torch.no_grad():
    _ = model(**inputs)
h.remove()
print("visual forward returned:", captured["type"])
out = captured["out"]
if torch.is_tensor(out):
    print("shape:", tuple(out.shape), "dtype:", out.dtype)
else:
    # tuple/dataclass
    for i, x in enumerate(out if isinstance(out, tuple) else [out]):
        if torch.is_tensor(x):
            print(f"  [{i}] shape={tuple(x.shape)} dtype={x.dtype}")
