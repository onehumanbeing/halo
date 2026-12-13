#!/usr/bin/env python3
"""Serverless H100 batch evaluator on Modal using the official Halo 1.3.0 Hopper image.

Runs BOTH `no_rag` and `rag` arms + general capability probes in one fast H100 pass,
supports base models (`Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-9B`) and PEFT LoRA adapters on HF Hub.

Usage (via henry secret run):
  henry secret run --redacted-output --timeout 900 \
    --bind MODAL_TOKEN_ID=halo-modal-token-id --bind MODAL_TOKEN_SECRET=halo-modal-token-secret \
    --bind HF_TOKEN=halo-hf-token -- \
    tools/modal.sh run scripts/modal_eval_vllm.py \
      --model Qwen/Qwen3.5-9B --arm-prefix qwen35_9b_base \
      --eval-file data/eval/fresh_seed2026.jsonl --seed 42
"""
import json
import os
import pathlib
import time
import modal

app = modal.App("halo-clinic-eval")

halo_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

hf_cache = modal.Volume.from_name("halo-hf-cache", create_if_missing=True)


@app.function(
    image=halo_image,
    gpu="H100",
    timeout=1800,
    volumes={"/hf_cache": hf_cache},
)
def run_batch_inference(
    model_id: str,
    lora_id: str,
    prompts_payload: list[dict],
    seed: int = 42,
    max_new_tokens: int = 600,
    batch_size: int = 16,
    hf_token: str = "",
) -> list[dict]:
    import re
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ["HF_HOME"] = "/hf_cache"
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    torch.manual_seed(seed)
    t_load = time.time()

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, token=hf_token or None)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # Load text-only CausalLM for Qwen3.5 (matches `text_only_model: true` in Halo SFT)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
        token=hf_token or None,
    )
    if lora_id:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, lora_id, token=hf_token or None)
        model = model.merge_and_unload()
    model.eval()
    load_s = round(time.time() - t_load, 2)
    print(f"Loaded {model_id} (lora={lora_id or 'none'}) in {load_s}s on {torch.cuda.get_device_name(0)}", flush=True)

    # Render chat prompts with thinking disabled so replies are crisp, fast, and directly comparable
    rendered = []
    for item in prompts_payload:
        try:
            text = tok.apply_chat_template(
                item["messages"],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            text = tok.apply_chat_template(
                item["messages"],
                tokenize=False,
                add_generation_prompt=True,
            )
        rendered.append(text)

    outputs = []
    t_gen = time.time()
    for start in range(0, len(rendered), batch_size):
        batch_texts = rendered[start : start + batch_size]
        enc = tok(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=3584).to("cuda")
        in_len = enc["input_ids"].shape[1]
        t0 = time.time()
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        dt = time.time() - t0
        per_item_s = round(dt / len(batch_texts), 3)
        for j, seq in enumerate(gen):
            new_toks = seq[in_len:]
            txt = tok.decode(new_toks, skip_special_tokens=True).strip()
            txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
            outputs.append({
                "key": prompts_payload[start + j]["key"],
                "reply": txt,
                "gen_tokens": int(len(new_toks)),
                "latency_s": per_item_s,
            })
        print(f"  Generated {min(start + batch_size, len(rendered))}/{len(rendered)} ({time.time()-t_gen:.1f}s)", flush=True)

    hf_cache.commit()
    return outputs


@app.local_entrypoint()
def main(
    model: str = "Qwen/Qwen3.5-9B",
    lora: str = "",
    arm_prefix: str = "qwen35_9b_base",
    eval_file: str = "data/eval/fresh_seed2026.jsonl",
    seed: int = 42,
    out_dir: str = "data/eval/generations",
    arms: str = "no_rag,rag",
    skip_general: bool = False,
):
    import sys
    root = pathlib.Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "scripts"))
    from eval_harness import GENERAL_PROBES

    arm_list = [a.strip() for a in arms.split(",") if a.strip()]
    arm_key_map = {
        "no_rag": "system_prompt_no_rag",
        "rag": "system_prompt_rag",
        "grep": "system_prompt_grep",
    }
    items = [json.loads(l) for l in open(root / eval_file) if l.strip()]
    payload = []
    for it in items:
        for arm in arm_list:
            sys_key = arm_key_map[arm]
            if sys_key in it:
                payload.append({
                    "key": f"{arm}::{it['id']}",
                    "messages": [{"role": "system", "content": it[sys_key]}, {"role": "user", "content": it["user_prompt"]}],
                })
    if not skip_general:
        for gp in GENERAL_PROBES:
            payload.append({
                "key": f"general::{gp['id']}",
                "messages": [{"role": "user", "content": gp["prompt"]}],
            })

    print(f"Dispatching {len(payload)} prompts to Modal H100 ({model}, lora={lora or 'none'})...")
    hf_token = os.environ.get("HF_TOKEN", "")
    results = run_batch_inference.remote(
        model_id=model,
        lora_id=lora,
        prompts_payload=payload,
        seed=seed,
        hf_token=hf_token,
    )

    out_path = root / out_dir / f"{arm_prefix}_seed{seed}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(
            {"model": model, "lora": lora, "arm_prefix": arm_prefix, "seed": seed, "eval_file": eval_file, "outputs": results},
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Saved {len(results)} generations -> {out_path}")
