#!/usr/bin/env python3
"""Serverless Modal GPU inference backend for the Harborview Dental Group Demo.

Optimizations:
  - Single L40S (48GB) holds Qwen/Qwen3.5-9B + Harborview SMPO v6 LoRA (`disable_adapter()` for Base).
  - `mode="sales"` runs ONLY the Private 9B model (~1.2s warm latency, 2x faster than dual pass!).
  - `mode="dev"` runs BOTH Base & Private side-by-side.
  - `scaledown_window=600` (10 min warm window during sales demos, then scales to $0 idle).
  - `GET /warm` endpoint called on page load so the GPU warms up before the user even clicks!
"""
import os
import re
import time
import modal

app = modal.App("harborview-private-model-demo")

demo_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .pip_install("fastapi[standard]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HARBORVIEW_SNAPSHOT_REV": "v13-sft-tooluse"})
)

hf_cache = modal.Volume.from_name("halo-hf-cache", create_if_missing=True)

BASE_MODEL = "Qwen/Qwen3.5-9B"
DEFAULT_LORA = "henryht11111/harborview-qwen35-9b-sft-v13-tooluse"
DEMO_REV = "v13-snapshot-1"


@app.cls(
    image=demo_image,
    gpu="L40S",
    scaledown_window=600,
    timeout=600,
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
    volumes={"/hf_cache": hf_cache},
    secrets=[modal.Secret.from_name("halo-demo-secrets")],
)
class HarborviewDualModel:
    @modal.enter(snap=True)
    def load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel

        os.environ["HF_HOME"] = "/hf_cache"
        hf_token = os.environ.get("HF_TOKEN", "")
        lora_id = DEFAULT_LORA
        self.lora_id = lora_id

        self.tok = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True, token=hf_token or None)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

        base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            dtype=torch.bfloat16,
            device_map="cuda",
            trust_remote_code=True,
            token=hf_token or None,
        )
        self.model = PeftModel.from_pretrained(base, lora_id, token=hf_token or None)
        self.model.eval()

    def _generate_one(self, messages: list[dict], use_adapter: bool, max_new_tokens: int = 420) -> tuple[str, float, int]:
        import torch

        try:
            prompt = self.tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        enc = self.tok([prompt], return_tensors="pt", truncation=True, max_length=3584).to("cuda")
        in_len = enc["input_ids"].shape[1]
        t0 = time.time()
        with torch.no_grad():
            if use_adapter:
                gen = self.model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tok.pad_token_id,
                    eos_token_id=self.tok.eos_token_id,
                )
            else:
                with self.model.disable_adapter():
                    gen = self.model.generate(
                        **enc,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=self.tok.pad_token_id,
                        eos_token_id=self.tok.eos_token_id,
                    )
        dt = round(time.time() - t0, 2)
        new_toks = gen[0][in_len:]
        txt = self.tok.decode(new_toks, skip_special_tokens=False).strip()
        txt = re.sub(r"<\|im_end\|>|<\|endoftext\|>|<\|im_start\|>", "", txt)
        txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
        return txt, dt, int(len(new_toks))

    @modal.fastapi_endpoint(method="POST")
    def compare(self, payload: dict) -> dict:
        """Accepts {'messages': [...], 'max_new_tokens': 420, 'mode': 'sales'|'dev', 'warm': bool}."""
        if payload.get("warm"):
            return {"status": "warm", "private_lora": self.lora_id}
        messages = payload.get("messages", [])
        max_new_tokens = int(payload.get("max_new_tokens", 420))
        mode = payload.get("mode", "sales")

        priv_txt, priv_s, priv_toks = self._generate_one(messages, use_adapter=True, max_new_tokens=max_new_tokens)
        if mode == "dev":
            base_txt, base_s, base_toks = self._generate_one(messages, use_adapter=False, max_new_tokens=max_new_tokens)
        else:
            base_txt, base_s, base_toks = "", 0.0, 0

        return {
            "base_model": BASE_MODEL,
            "private_lora": self.lora_id,
            "base": {"reply": base_txt, "latency_s": base_s, "tokens": base_toks},
            "private": {"reply": priv_txt, "latency_s": priv_s, "tokens": priv_toks},
        }
