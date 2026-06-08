"""Pre-download Qwen2.5-VL-7B-Instruct so the main run does not block on I/O."""
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

NAME = "Qwen/Qwen2.5-VL-7B-Instruct"

print(f"Fetching processor for {NAME} ...")
AutoProcessor.from_pretrained(NAME)
print(f"Fetching model weights for {NAME} (this is ~16 GB) ...")
Qwen2_5_VLForConditionalGeneration.from_pretrained(NAME)
print("Done.")
