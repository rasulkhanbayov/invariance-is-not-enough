#!/usr/bin/env python3
"""
rendequiv_infer.py
==================
Phase 2 inference harness for "Invariance Is Not Enough" (3-ACL / ECS paper).

Reads a REND-EQUIV manifest.jsonl (built by rendeq_edits.py), runs each instance
through a VLM, and writes a JSONL inference log. The log is then fed to the offline
scorer (rendequiv_score.py) which loads ground truth and computes ECS + REA metrics.

LABEL-FREE DISCIPLINE (critical — do not break):
  - The manifest's `answer` field and each edit's `phi_answer` field are NEVER loaded
    during inference (they are popped from every record immediately after reading).
  - ECS is computed by rendequiv_score.py from (ŷ_base, ŷ_g, phi_g(a*)) offline.
  - If you add code that reads `answer` or `phi_answer` here, you have broken the
    contribution.

For each instance the harness runs:
  1. Base render (renderings[0], the base style theta_0) -> ŷ_base
  2. Each edit image in edits[] -> ŷ_g per edit

Output record per (instance, edit):
  {instance_id, family, qtype, answer_type, question_text,
   model, seed,
   base_image, base_raw, base_parsed,           <- ŷ_base
   edit_id, edit_operator, edit_phi_type, edit_params,
   edit_image, edit_raw, edit_parsed,            <- ŷ_g
   base_mean_logprob, edit_mean_logprob,
   latency_base_s, latency_edit_s}

There is also one record with edit_id=null for the K invariance re-renderings
(used by the REA baseline): those records have keys base_image, base_raw,
base_parsed only, plus style_idx and style fields.

Usage:
    # 50-instance pilot, bar family, one model
    python rendequiv_infer.py \\
        --manifest /ephemeral/3-ACL/rendeq_equiv_v1/manifest.jsonl \\
        --img-dir  /ephemeral/3-ACL/rendeq_equiv_v1/images \\
        --model    Qwen/Qwen2.5-VL-7B-Instruct \\
        --out      /ephemeral/3-ACL/results/pilot_qwen7b_seed0.jsonl \\
        --seed 0   --n 50

    # Full E1 run, seed 0
    python rendequiv_infer.py \\
        --manifest /ephemeral/3-ACL/rendeq_equiv_v1/manifest.jsonl \\
        --img-dir  /ephemeral/3-ACL/rendeq_equiv_v1/images \\
        --model    Qwen/Qwen2.5-VL-7B-Instruct \\
        --out      /ephemeral/3-ACL/results/e1_qwen7b_seed0.jsonl \\
        --seed 0
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

HF_CACHE_DIR = os.path.expanduser("~/.cache/huggingface")

# ---------------------------------------------------------------------------
# Prompt templates (same as render-equivalence harness — consistent across papers)
# ---------------------------------------------------------------------------

PROMPT_TEMPLATES: Dict[str, str] = {
    "value_read": (
        "Look at the chart carefully.\n"
        "{question}\n\n"
        "Respond with exactly one line in this format:\n"
        "Answer: <number>\n"
        "Give only the number, no units, no explanation."
    ),
    "comparison": (
        "Look at the chart carefully.\n"
        "{question}\n\n"
        "Respond with exactly one line in this format:\n"
        "Answer: <label>\n"
        "Give only the label that is larger, exactly as it appears in the chart."
    ),
    "extremum": (
        "Look at the chart carefully.\n"
        "{question}\n\n"
        "Respond with exactly one line in this format:\n"
        "Answer: <label>\n"
        "Give only the label (category or series name), exactly as it appears in the chart."
    ),
    "arithmetic": (
        "Look at the chart carefully.\n"
        "{question}\n\n"
        "Respond with exactly one line in this format:\n"
        "Answer: <number>\n"
        "Give only the number, no units, no explanation."
    ),
    "trend_sign": (
        "Look at the chart carefully.\n"
        "{question}\n\n"
        "Respond with exactly one line in this format:\n"
        "Answer: increasing\n"
        "or\n"
        "Answer: decreasing\n"
        "Give only one of those two words, nothing else."
    ),
}

UNPARSEABLE = "__UNPARSEABLE__"

# ---------------------------------------------------------------------------
# Answer parser
# ---------------------------------------------------------------------------

_ANSWER_RE = re.compile(r"(?i)answer\s*:\s*(.+)")


def parse_answer(raw: str, answer_type: str) -> str:
    """Extract the answer from raw model output. Returns UNPARSEABLE on failure."""
    text = raw.strip()
    if not text:
        return UNPARSEABLE

    for line in reversed(text.splitlines()):
        m = _ANSWER_RE.search(line.strip())
        if m:
            val = m.group(1).strip()
            if not val:
                continue
            if answer_type == "numeric":
                clean = val.replace(",", "").replace(" ", "")
                try:
                    float(clean)
                    return clean
                except ValueError:
                    return UNPARSEABLE
            else:
                return val

    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if len(lines) == 1:
        val = lines[0]
        if answer_type == "numeric":
            clean = val.replace(",", "").replace(" ", "")
            try:
                float(clean)
                return clean
            except ValueError:
                pass
        else:
            check_val = re.sub(r"\s*\([^)]*\)\s*$", "", val).strip()
            if len(check_val.split()) <= 6 and "." not in check_val and check_val:
                return check_val

    return UNPARSEABLE


# ---------------------------------------------------------------------------
# Manifest loader — structurally removes answer and phi_answer fields
# ---------------------------------------------------------------------------

def load_model_view(manifest_path: str, n: Optional[int] = None,
                    family_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load manifest records with answer and phi_answer fields removed.

    This is the structural guarantee that inference never sees ground truth.
    phi_answer is stripped from every edit record. The offline scorer reloads
    the manifest separately to access phi_answer for ECS computation.
    """
    records = []
    with open(manifest_path, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if n is not None and len(records) >= n:
                break
            rec = json.loads(line)
            if family_filter and rec.get("family") != family_filter:
                continue
            rec.pop("answer", None)                    # NEVER pass to model
            for edit in rec.get("edits", []):
                edit.pop("phi_answer", None)           # NEVER pass to ECS during inference
            records.append(rec)
    return records


# ---------------------------------------------------------------------------
# Image loader
# ---------------------------------------------------------------------------

def load_image_pil(path: str):
    from PIL import Image
    return Image.open(path).convert("RGB")


# ---------------------------------------------------------------------------
# Inference engine (identical to render-equivalence harness — all patches
# for InternVL / transformers 5.x compatibility carried over)
# ---------------------------------------------------------------------------

class _HFEngine:
    def __init__(self, model_id: str):
        import torch
        from transformers import (
            AutoProcessor, AutoTokenizer, AutoModelForCausalLM,
            Qwen2_5_VLForConditionalGeneration,
        )

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_id = model_id
        print(f"[engine] loading {model_id} via HF transformers on {self.device} ...")

        self.processor = AutoProcessor.from_pretrained(
            model_id, trust_remote_code=True, cache_dir=HF_CACHE_DIR,
        )

        self.is_internvl = "InternVL" in model_id

        if self.is_internvl:
            # AutoProcessor resolves to a CLIPImageProcessor for InternVL2 checkpoints
            # (image-only preprocessor -- no tokenizer methods). InternVL2's chat flow
            # needs a real tokenizer (InternLM2Tokenizer, SentencePiece-based) for
            # building the prompt, resolving <IMG_CONTEXT>/sep token ids, and decoding
            # generated ids. Load it separately, alongside (not instead of) the
            # image processor.
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_id, trust_remote_code=True, cache_dir=HF_CACHE_DIR,
            )
        if "Qwen2.5-VL" in model_id or "Qwen2-VL" in model_id:
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_id,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True,
                cache_dir=HF_CACHE_DIR,
            )
        elif self.is_internvl:
            from transformers import AutoModel
            from transformers.modeling_utils import PreTrainedModel
            from transformers.generation.utils import GenerationMixin

            _orig_move = PreTrainedModel._move_missing_keys_from_meta_to_device
            def _safe_move(self_model, missing_keys, device_map, device_mesh=None, hf_quantizer=None):
                if not hasattr(self_model, "all_tied_weights_keys"):
                    self_model.all_tied_weights_keys = {}
                return _orig_move(self_model, missing_keys, device_map, device_mesh, hf_quantizer)
            PreTrainedModel._move_missing_keys_from_meta_to_device = _safe_move
            try:
                self.model = AutoModel.from_pretrained(
                    model_id,
                    torch_dtype=torch.bfloat16,
                    trust_remote_code=True,
                    cache_dir=HF_CACHE_DIR,
                ).to(self.device)
            finally:
                PreTrainedModel._move_missing_keys_from_meta_to_device = _orig_move

            # Reinit non-persistent rotary buffers (transformers 5.x meta-tensor issue)
            device = next(self.model.parameters()).device
            for module in self.model.modules():
                if "RotaryEmbedding" in type(module).__name__ and hasattr(module, "_set_cos_sin_cache"):
                    inv_freq = 1.0 / (
                        module.base ** (
                            torch.arange(0, module.dim, 2, dtype=torch.float32, device=device)
                            / module.dim
                        )
                    )
                    module.register_buffer("inv_freq", inv_freq, persistent=False)
                    module._set_cos_sin_cache(
                        seq_len=module.max_position_embeddings,
                        device=device,
                        dtype=torch.bfloat16,
                    )

            from transformers import GenerationConfig
            from transformers.cache_utils import DynamicCache
            lm = getattr(self.model, "language_model", None)
            if lm is not None and not isinstance(lm, GenerationMixin):
                lm.__class__ = type(lm.__class__.__name__, (lm.__class__, GenerationMixin), {})
            if lm is not None and not hasattr(lm, "generation_config"):
                lm.generation_config = GenerationConfig()
            if lm is not None:
                _orig_prep = lm.__class__.prepare_inputs_for_generation
                def _safe_prep(self_lm, input_ids, past_key_values=None,
                               inputs_embeds=None, attention_mask=None, **kwargs):
                    if isinstance(past_key_values, DynamicCache):
                        initialized = (len(past_key_values.layers) > 0
                                       and past_key_values.layers[0].is_initialized)
                        if not initialized:
                            past_key_values = None
                    if past_key_values is not None:
                        inputs_embeds = None
                    # InternLM2's own prepare_inputs_for_generation (the thing _orig_prep
                    # points to) only (re)builds position_ids from attention_mask, and
                    # only slices a pre-supplied position_ids down to the current step's
                    # input_ids length, when it receives position_ids=None. Modern
                    # transformers (>=4.49) generate() loops proactively carry a running,
                    # ever-growing position_ids tensor forward across steps via
                    # model_kwargs and pass it back in as a kwarg on every call --
                    # InternLM2's legacy code has no logic to slice a *pre-supplied*
                    # position_ids (that slicing path is gated behind `position_ids is
                    # None`), so from generation step 2 onward it silently forwards the
                    # FULL, un-sliced position_ids (length = whole running sequence)
                    # into apply_rotary_pos_emb. There `cos = cos[position_ids]` then
                    # broadcasts against a query tensor of length 1 (the single new
                    # token), silently expanding query_states from length 1 to the full
                    # sequence length with no shape check catching it -- this is what
                    # produces the "Attention weights should be of size (1, H, 1, S) but
                    # is (1, H, S, ~2S)" error. Dropping position_ids here forces
                    # InternLM2's own None-triggered fallback (arange(past_len, past_len
                    # + seq_len)) to run instead, which correctly derives a length-1
                    # position_ids on every step after the first.
                    kwargs.pop("position_ids", None)
                    return _orig_prep(self_lm, input_ids, past_key_values=past_key_values,
                                      inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                                      **kwargs)
                lm.__class__.prepare_inputs_for_generation = _safe_prep
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True,
                cache_dir=HF_CACHE_DIR,
            )
        self.model.eval()
        print(f"[engine] model loaded.")

    def generate_one(self, text: str, image_path: str,
                     temperature: float = 0.0,
                     max_new_tokens: int = 64) -> Tuple[str, Optional[float]]:
        import torch
        image = load_image_pil(image_path)

        if self.is_internvl:
            import importlib
            import torchvision.transforms as T
            from torchvision.transforms.functional import InterpolationMode

            IMAGENET_MEAN = (0.485, 0.456, 0.406)
            IMAGENET_STD  = (0.229, 0.224, 0.225)
            transform = T.Compose([
                T.Resize((448, 448), interpolation=InterpolationMode.BICUBIC),
                T.ToTensor(),
                T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])
            device = next(self.model.parameters()).device
            pixel_values = transform(image).unsqueeze(0).to(device, dtype=torch.bfloat16)

            conv_mod = importlib.import_module(
                "transformers_modules.OpenGVLab.InternVL2_hyphen_8B"
                ".6fb9ad6924f69424e57fab2ab061d707688f0296.conversation"
            )
            template = conv_mod.get_conv_template(self.model.template)
            template.system_message = self.model.system_message
            eos_token_id = self.tokenizer.convert_tokens_to_ids(template.sep.strip())
            self.model.img_context_token_id = self.tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")

            question = f"<image>\n{text}"
            template.append_message(template.roles[0], question)
            template.append_message(template.roles[1], None)
            query = template.get_prompt()
            image_tokens = "<img>" + "<IMG_CONTEXT>" * self.model.num_image_token + "</img>"
            query = query.replace("<image>", image_tokens, 1)

            model_inputs = self.tokenizer(query, return_tensors="pt")
            input_ids = model_inputs["input_ids"].to(device)
            attn_mask = model_inputs["attention_mask"].to(device)

            gen_out = self.model.generate(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,
                do_sample=(temperature > 0),
                temperature=temperature if temperature > 0 else None,
                eos_token_id=eos_token_id,
                output_scores=True,
                return_dict_in_generate=True,
            )
            # NOTE: unlike a plain text-only LM.generate(input_ids=...) call, InternVLChatModel.generate()
            # (see modeling_internvl_chat.py's InternVLChatModel.generate) always builds `inputs_embeds`
            # internally from `input_ids` + the vision features and calls
            # `self.language_model.generate(inputs_embeds=input_embeds, ...)` -- it never forwards our
            # `input_ids` down to the underlying LM. Per transformers' generate() internals
            # (_prepare_attention_mask_for_generation / _prepare_model_inputs), when only `inputs_embeds`
            # is supplied to the LM's own generate() call, the placeholder `input_ids` it seeds internally
            # has shape (batch, 0) -- i.e. length 0, not len(prompt). So `gen_out.sequences[0]` returned
            # here already contains ONLY the newly generated tokens, not prompt+continuation. This matches
            # the reference `InternVLChatModel.chat()` implementation, which decodes
            # `generation_output` directly with zero slicing. Slicing off `input_len` tokens (the actual
            # prompt length) here was discarding the *entire* generated response, producing an always-empty
            # string with no error (bug #3).
            new_token_ids = gen_out.sequences[0]
            response = self.tokenizer.decode(new_token_ids, skip_special_tokens=True).strip()
            sep = template.sep.strip()
            if sep in response:
                response = response.split(sep)[0].strip()

            lp = None
            if gen_out.scores:
                import torch.nn.functional as F
                log_probs = []
                for step_idx, step_scores in enumerate(gen_out.scores):
                    if step_idx >= len(new_token_ids):
                        break
                    tok_id = new_token_ids[step_idx].item()
                    lp_step = F.log_softmax(step_scores[0], dim=-1)[tok_id].item()
                    log_probs.append(lp_step)
                if log_probs:
                    lp = sum(log_probs) / len(log_probs)
            return response, lp

        # Qwen2.5-VL path
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": text},
        ]}]
        try:
            from qwen_vl_utils import process_vision_info
            prompt_text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self.processor(
                text=[prompt_text], images=image_inputs, videos=video_inputs,
                padding=True, return_tensors="pt",
            ).to(self.device)
        except Exception:
            inputs = self.processor(
                text=text, images=image, return_tensors="pt", padding=True
            ).to(self.device)

        do_sample = temperature > 0
        gen_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=do_sample,
                          output_scores=True, return_dict_in_generate=True)
        if do_sample:
            gen_kwargs["temperature"] = temperature

        with torch.no_grad():
            out = self.model.generate(**inputs, **gen_kwargs)

        input_len = inputs["input_ids"].shape[1]
        generated_ids = out.sequences[0][input_len:]
        raw = self.processor.decode(generated_ids, skip_special_tokens=True)

        lp = None
        if out.scores:
            import torch.nn.functional as F
            token_lps = []
            for score, tok_id in zip(out.scores, generated_ids.tolist()):
                log_probs = F.log_softmax(score[0], dim=-1)
                token_lps.append(log_probs[tok_id].item())
            lp = float(sum(token_lps) / len(token_lps)) if token_lps else None

        return raw, lp


def build_engine(model_id: str, gpu_memory_utilization: float = 0.90, backend: str = "auto",
                  api_key_file: Optional[str] = None):
    if backend == "hf":
        return _HFEngine(model_id)
    if backend == "openrouter":
        from openrouter_engine import OpenRouterEngine
        return OpenRouterEngine(model_id, api_key_file=api_key_file)
    if backend in ("vllm", "auto"):
        try:
            from vllm import LLM
            engine = LLM(model=model_id, trust_remote_code=True,
                         gpu_memory_utilization=gpu_memory_utilization,
                         max_model_len=4096, dtype="bfloat16",
                         download_dir=HF_CACHE_DIR)
            engine._backend = "vllm"
            return engine
        except Exception as exc:
            if backend == "vllm":
                raise
            print(f"[engine] vLLM unavailable ({exc}); falling back to HF transformers")
    return _HFEngine(model_id)


def _run_one(engine, prompt: str, img_path: str,
             temperature: float = 0.0, max_new_tokens: int = 64) -> Tuple[str, Optional[float]]:
    if isinstance(engine, _HFEngine):
        return engine.generate_one(prompt, img_path, temperature, max_new_tokens)
    from openrouter_engine import OpenRouterEngine
    if isinstance(engine, OpenRouterEngine):
        return engine.generate_one(prompt, img_path, temperature, max_new_tokens)
    from vllm import SamplingParams
    sampling = SamplingParams(temperature=temperature, max_tokens=max_new_tokens, logprobs=1)
    img_bytes = open(img_path, "rb").read()
    outputs = engine.generate(
        [{"prompt": prompt, "multi_modal_data": {"image": img_bytes}}],
        sampling_params=sampling,
    )
    completion = outputs[0].outputs[0]
    raw = completion.text
    lp = None
    if completion.logprobs:
        token_lps = [
            max(d.values()) if isinstance(d, dict) else d
            for d in completion.logprobs if d is not None
        ]
        lp = float(sum(token_lps) / len(token_lps)) if token_lps else None
    return raw, lp


# ---------------------------------------------------------------------------
# Main inference loop
# ---------------------------------------------------------------------------

def run_inference(
    manifest_path: str,
    img_dir: str,
    model_id: str,
    out_path: str,
    n: Optional[int] = None,
    seed: int = 0,
    temperature: float = 0.0,
    max_new_tokens: int = 64,
    gpu_memory_utilization: float = 0.90,
    backend: str = "auto",
    family: Optional[str] = None,
    run_invariance: bool = True,
    run_edits: bool = True,
    api_key_file: Optional[str] = None,
):
    """Full ECS inference run.

    Writes one JSONL record per (instance, edit). Optionally also writes
    invariance-set records (K re-renderings) for the REA baseline.

    LABEL-FREE: `answer` and `phi_answer` are structurally absent from all records.
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    records = load_model_view(manifest_path, n=n, family_filter=family)
    print(f"[infer] loaded {len(records)} instances | model={model_id} seed={seed}")
    print(f"[infer] run_invariance={run_invariance} run_edits={run_edits}")
    print(f"[infer] out={out_path}")

    engine = build_engine(model_id, gpu_memory_utilization, backend, api_key_file=api_key_file)

    n_written = 0
    n_base_parsed = 0
    n_base_total = 0
    n_edit_parsed = 0
    n_edit_total = 0

    with open(out_path, "w", encoding="utf-8") as out_fh:
        for rec_idx, rec in enumerate(records):
            iid = rec["instance_id"]
            fam = rec["family"]
            qtype = rec["question"]["qtype"]
            atype = rec["question"]["answer_type"]
            qtext = rec["question"]["text"]
            tmpl = PROMPT_TEMPLATES.get(qtype, PROMPT_TEMPLATES["value_read"])
            prompt = tmpl.format(question=qtext)

            # -- Step 1: Run BASE render (rendering[0] = base style theta_0) --
            base_rend = rec["renderings"][0]
            base_img = os.path.join(img_dir, base_rend["image"])
            t0 = time.perf_counter()
            try:
                base_raw, base_lp = _run_one(engine, prompt, base_img, temperature, max_new_tokens)
            except Exception as exc:
                base_raw, base_lp = f"ERROR: {exc}", None
            base_latency = time.perf_counter() - t0
            base_parsed = parse_answer(base_raw, atype)
            n_base_total += 1
            if base_parsed != UNPARSEABLE:
                n_base_parsed += 1

            # -- Step 2: Run each EDIT image --
            if run_edits:
                for edit in rec.get("edits", []):
                    edit_img_name = edit.get("image")
                    if not edit_img_name:
                        continue
                    edit_img = os.path.join(img_dir, edit_img_name)
                    t1 = time.perf_counter()
                    try:
                        edit_raw, edit_lp = _run_one(engine, prompt, edit_img,
                                                      temperature, max_new_tokens)
                    except Exception as exc:
                        edit_raw, edit_lp = f"ERROR: {exc}", None
                    edit_latency = time.perf_counter() - t1
                    edit_parsed = parse_answer(edit_raw, atype)
                    n_edit_total += 1
                    if edit_parsed != UNPARSEABLE:
                        n_edit_parsed += 1

                    out_rec = {
                        "instance_id": iid,
                        "family": fam,
                        "qtype": qtype,
                        "answer_type": atype,
                        "question_text": qtext,
                        "model": model_id,
                        "seed": seed,
                        "record_type": "ecs",
                        # Base answer (ŷ_base) — ECS uses this as the reference
                        "base_image": base_rend["image"],
                        "base_raw": base_raw,
                        "base_parsed": base_parsed,
                        "base_mean_logprob": base_lp,
                        "latency_base_s": base_latency,
                        # Edit answer (ŷ_g) — ECS checks phi_g(ŷ_base) == ŷ_g
                        "edit_id": edit["edit_id"],
                        "edit_operator": edit["operator"],
                        "edit_phi_type": edit["phi_type"],
                        "edit_params": edit["params"],
                        "edit_image": edit_img_name,
                        "edit_raw": edit_raw,
                        "edit_parsed": edit_parsed,
                        "edit_mean_logprob": edit_lp,
                        "latency_edit_s": edit_latency,
                        # phi_answer is ABSENT — loaded offline by scorer only
                    }
                    out_fh.write(json.dumps(out_rec) + "\n")
                    n_written += 1

            # -- Step 3 (optional): Write invariance re-renderings for REA baseline --
            if run_invariance:
                for rend in rec["renderings"]:
                    rend_img = os.path.join(img_dir, rend["image"])
                    if rend["index"] == 0:
                        # base render already run above — reuse result
                        rend_raw, rend_lp, rend_latency = base_raw, base_lp, base_latency
                        rend_parsed = base_parsed
                    else:
                        t2 = time.perf_counter()
                        try:
                            rend_raw, rend_lp = _run_one(engine, prompt, rend_img,
                                                          temperature, max_new_tokens)
                        except Exception as exc:
                            rend_raw, rend_lp = f"ERROR: {exc}", None
                        rend_latency = time.perf_counter() - t2
                        rend_parsed = parse_answer(rend_raw, atype)

                    out_rec = {
                        "instance_id": iid,
                        "family": fam,
                        "qtype": qtype,
                        "answer_type": atype,
                        "question_text": qtext,
                        "model": model_id,
                        "seed": seed,
                        "record_type": "invariance",
                        "style_idx": rend["index"],
                        "style": rend.get("style", {}),
                        "base_image": rend["image"],
                        "base_raw": rend_raw,
                        "base_parsed": rend_parsed,
                        "base_mean_logprob": rend_lp,
                        "latency_base_s": rend_latency,
                    }
                    out_fh.write(json.dumps(out_rec) + "\n")
                    n_written += 1

            if (rec_idx + 1) % 10 == 0 or rec_idx == len(records) - 1:
                br = n_base_parsed / n_base_total if n_base_total else 0
                er = n_edit_parsed / n_edit_total if n_edit_total else 0
                print(f"[infer] {rec_idx+1}/{len(records)} instances | "
                      f"base parse={br:.1%} | edit parse={er:.1%} | "
                      f"{n_written} records written")

    print(f"\n[infer] DONE: {n_written} records -> {out_path}")
    print(f"[infer] base parse-success: {n_base_parsed}/{n_base_total} = "
          f"{n_base_parsed/n_base_total:.1%}" if n_base_total else "[infer] no base runs")
    if n_edit_total:
        print(f"[infer] edit parse-success: {n_edit_parsed}/{n_edit_total} = "
              f"{n_edit_parsed/n_edit_total:.1%}")

    # Gate checks
    base_rate = n_base_parsed / n_base_total if n_base_total else 0
    edit_rate = n_edit_parsed / n_edit_total if n_edit_total else 0
    if base_rate < 0.95:
        print(f"[infer] WARNING: base parse-success {base_rate:.1%} < 95% — fix prompt/parser")
    if n_edit_total and edit_rate < 0.90:
        print(f"[infer] WARNING: edit parse-success {edit_rate:.1%} < 90% — check edit renderer")

    return {
        "n_written": n_written,
        "n_base_total": n_base_total,
        "n_base_parsed": n_base_parsed,
        "base_parse_rate": base_rate,
        "n_edit_total": n_edit_total,
        "n_edit_parsed": n_edit_parsed,
        "edit_parse_rate": edit_rate,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="ECS inference harness (3-ACL / REND-EQUIV)")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--model", required=True,
                    help="HF model ID, e.g. Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=None,
                    help="Limit to first N instances (for pilot gate)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--backend", choices=["auto", "hf", "vllm", "openrouter"], default="auto")
    ap.add_argument("--family", default=None,
                    help="Only run this chart family (for pilot; default: all)")
    ap.add_argument("--no-invariance", action="store_true",
                    help="Skip invariance re-renderings (saves time if REA already computed)")
    ap.add_argument("--no-edits", action="store_true",
                    help="Skip edit inference (for invariance-only baseline run)")
    ap.add_argument("--api-key-file", default=None,
                    help="Path to a file containing the OpenRouter API key "
                         "(only used with --backend openrouter)")
    args = ap.parse_args()

    run_inference(
        manifest_path=args.manifest,
        img_dir=args.img_dir,
        model_id=args.model,
        out_path=args.out,
        n=args.n,
        seed=args.seed,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        gpu_memory_utilization=args.gpu_mem,
        backend=args.backend,
        family=args.family,
        run_invariance=not args.no_invariance,
        run_edits=not args.no_edits,
        api_key_file=args.api_key_file,
    )
