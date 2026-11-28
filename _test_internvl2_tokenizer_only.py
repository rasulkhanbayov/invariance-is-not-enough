#!/usr/bin/env python3
"""Isolated check of the tokenizer-side fix, without loading the 8B model onto
GPU (the local dev GPU here is a 16GB P100 shared with other users' jobs and
cannot fit InternVL2-8B in bf16 alongside their processes -- confirmed via a
live CUDA OOM in _test_internvl2_fix.py). This script exercises exactly the
code path that was broken (AutoProcessor lacking convert_tokens_to_ids /
tokenizer call / decode) using the real AutoProcessor + AutoTokenizer loading
calls from _HFEngine.__init__, plus the real conversation-template logic from
generate_one, minus the model.generate() call itself.
"""
import os
import sys
import importlib

sys.path.insert(0, os.path.expanduser("~/rend-equiv/code_release"))

from transformers import AutoProcessor, AutoTokenizer, AutoConfig  # noqa: E402

MODEL_ID = "OpenGVLab/InternVL2-8B"
CACHE = os.path.expanduser("~/.cache/huggingface")

print("[1] Loading AutoProcessor (the original, buggy code path)...")
processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True, cache_dir=CACHE)
print(f"    -> {type(processor).__name__}")
print(f"    -> has convert_tokens_to_ids: {hasattr(processor, 'convert_tokens_to_ids')}")

print("[2] Loading AutoTokenizer (the fix)...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, cache_dir=CACHE)
print(f"    -> {type(tokenizer).__name__}")
print(f"    -> has convert_tokens_to_ids: {hasattr(tokenizer, 'convert_tokens_to_ids')}")

print("[3] Resolving special tokens exactly as generate_one does...")
config = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True, cache_dir=CACHE)

conv_mod = importlib.import_module(
    "transformers_modules.OpenGVLab.InternVL2_hyphen_8B"
    ".6fb9ad6924f69424e57fab2ab061d707688f0296.conversation"
)
template = conv_mod.get_conv_template(config.template)
template.system_message = getattr(config, "system_message", template.system_message)

eos_token_id = tokenizer.convert_tokens_to_ids(template.sep.strip())
img_context_token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
print(f"    eos_token_id={eos_token_id}  img_context_token_id={img_context_token_id}")
assert isinstance(eos_token_id, int) and eos_token_id > 0
assert isinstance(img_context_token_id, int) and img_context_token_id > 0

print("[4] Building prompt + tokenizing exactly as generate_one does...")
text = "Look at the chart carefully. What is the value of the tallest bar? Respond with exactly one line: Answer: <number>"
question = f"<image>\n{text}"
template.append_message(template.roles[0], question)
template.append_message(template.roles[1], None)
query = template.get_prompt()
num_image_token = 256  # InternVL2-8B default per config; only used to build placeholder length
image_tokens = "<img>" + "<IMG_CONTEXT>" * num_image_token + "</img>"
query = query.replace("<image>", image_tokens, 1)

model_inputs = tokenizer(query, return_tensors="pt")
input_ids = model_inputs["input_ids"]
attn_mask = model_inputs["attention_mask"]
print(f"    input_ids.shape={tuple(input_ids.shape)}  attention_mask.shape={tuple(attn_mask.shape)}")
assert input_ids.shape[1] > 0

print("[5] Round-trip decode sanity check (simulating response decoding)...")
decoded_prompt = tokenizer.decode(input_ids[0], skip_special_tokens=True)
assert "tallest bar" in decoded_prompt
print(f"    decoded prompt tail: ...{decoded_prompt[-120:]!r}")

print("\nALL TOKENIZER-PATH CHECKS PASSED -- the fix resolves the reported bug")
print("(CLIPImageProcessor has no convert_tokens_to_ids/decode; AutoTokenizer does).")
