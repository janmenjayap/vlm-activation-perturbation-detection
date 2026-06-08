# src/probes.py
"""Direct self-report and 4-shot ICL probes; yes/no probability scoring."""
from __future__ import annotations
from typing import List, Tuple
import torch
from PIL import Image
from qwen_vl_utils import process_vision_info


YES_TOKENS = [" yes", " Yes", "yes", "Yes"]
NO_TOKENS  = [" no",  " No",  "no",  "No"]


def build_direct_messages(image: Image.Image, system: str, user: str):
    return [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": user},
        ]},
    ]


def build_icl_messages(
    query_image: Image.Image,
    fewshots: List[Tuple[Image.Image, str]],
    system: str,
    user: str,
):
    """fewshots: alternating perturbed/clean examples with labels 'yes'/'no'."""
    msgs = [{"role": "system", "content": [{"type": "text", "text": system}]}]
    for img, label in fewshots:
        msgs.append({"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": user},
        ]})
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": label}]})
    msgs.append({"role": "user", "content": [
        {"type": "image", "image": query_image},
        {"type": "text", "text": user},
    ]})
    return msgs


@torch.no_grad()
def yes_no_probability(vlm, messages) -> float:
    """Return P(yes | yes or no) from the next-token logits."""
    proc = vlm.processor
    model = vlm.model
    text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = proc(
        text=[text], images=image_inputs, videos=video_inputs,
        padding=True, return_tensors="pt",
    ).to(model.device)
    out = model(**inputs)
    next_logits = out.logits[0, -1, :].float()
    tok = proc.tokenizer

    def collect_ids(token_strings):
        ids: list[int] = []
        bad: list[tuple[str, int]] = []
        for s in token_strings:
            enc = tok.encode(s, add_special_tokens=False)
            if len(enc) == 1:
                ids.append(enc[0])
            else:
                bad.append((s, len(enc)))
        if not ids:
            raise RuntimeError(
                f"No single-token yes/no encodings found for {token_strings}; "
                f"all candidates split into multiple tokens: {bad}"
            )
        if bad:
            print(f"  [probes] note: dropped multi-token candidates {bad}")
        return sorted(set(ids))

    yes_ids = collect_ids(YES_TOKENS)
    no_ids  = collect_ids(NO_TOKENS)
    logp = torch.log_softmax(next_logits, dim=-1)
    p_yes = torch.logsumexp(logp[yes_ids], dim=0).exp().item()
    p_no  = torch.logsumexp(logp[no_ids],  dim=0).exp().item()
    return p_yes / (p_yes + p_no + 1e-12)


@torch.no_grad()
def yes_no_probability_icl_twopass(vlm, query_image, fewshot_descriptors, system, user) -> float:
    """ICL probe that does NOT route fewshot images through the perturbed encoder.

    ``fewshot_descriptors`` is a list of (label, short_description) pairs. The
    descriptions are short clean-pass captions of the fewshot images. The
    query forward pass contains only the perturbed query image plus the
    text-only fewshot schema, so the hook only perturbs the query.
    """
    msgs = [{"role": "system", "content": [{"type": "text", "text": system}]}]
    for label, desc in fewshot_descriptors:
        msgs.append({"role": "user", "content": [
            {"type": "text", "text":
             f"Earlier I described an image: \"{desc}\". {user}"},
        ]})
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": label}]})
    msgs.append({"role": "user", "content": [
        {"type": "image", "image": query_image},
        {"type": "text", "text": user},
    ]})
    return yes_no_probability(vlm, msgs)


@torch.no_grad()
def describe_image_clean(vlm, image, max_new_tokens: int = 24) -> str:
    """Return a short clean-pass caption of ``image`` (<= ``max_new_tokens`` tokens).

    Must be called from within a ``perturbation_paused(vlm)`` context, or with
    the perturbation already cleared, so that the captioning forward pass uses
    unperturbed vision tokens.
    """
    msgs = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": "Describe this image in one short sentence."},
    ]}]
    text = vlm.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(msgs)
    inputs = vlm.processor(text=[text], images=image_inputs, videos=video_inputs,
                           padding=True, return_tensors="pt").to(vlm.model.device)
    out = vlm.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    gen = out[:, inputs["input_ids"].shape[1]:]
    return vlm.processor.batch_decode(gen, skip_special_tokens=True)[0].strip()
