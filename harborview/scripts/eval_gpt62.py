#!/usr/bin/env python3
"""Evaluate OpenAI frontier flagship `openai/gpt-6.2-sol` on OpenRouter across all 3 benchmarks:
  - `rbac_eval.jsonl` (`rag`, `grep`)
  - `fresh_seed2026.jsonl` (`rag`, `grep`)
  - `instinct_hard_eval.jsonl` (`rag`)
"""
import json
import os
import pathlib
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = pathlib.Path(__file__).resolve().parents[1]
OR_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "openai/gpt-6.2-sol"


def call_or(messages: list[dict], api_key: str) -> tuple[str, float]:
    body = json.dumps({"model": MODEL, "messages": messages, "temperature": 0.0, "max_tokens": 650}).encode("utf-8")
    req = urllib.request.Request(
        OR_URL, data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return (data["choices"][0]["message"].get("content") or "").strip(), round(time.time() - t0, 3)
        except urllib.error.HTTPError as he:
            err_body = he.read().decode("utf-8", errors="ignore")[:300]
            if he.code in (400, 403):
                print(f"  [or {he.code}] {err_body}", flush=True)
                return f"[Provider moderation blocked: HTTP {he.code}]", round(time.time() - t0, 3)
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))
    return "", 0.0


def run_file(eval_file: str, arms: list[str], arm_prefix: str, api_key: str):
    items = [json.loads(l) for l in open(ROOT / eval_file) if l.strip()]
    arm_key_map = {"no_rag": "system_prompt_no_rag", "rag": "system_prompt_rag", "grep": "system_prompt_grep"}
    jobs = []
    for it in items:
        for arm in arms:
            jobs.append((f"{arm}::{it['id']}", [{"role": "system", "content": it[arm_key_map[arm]]}, {"role": "user", "content": it["user_prompt"]}]))

    outputs = []
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(call_or, msgs, api_key): key for key, msgs in jobs}
        done = 0
        for fut in as_completed(futs):
            done += 1
            key = futs[fut]
            reply, lat = fut.result()
            outputs.append({"key": key, "reply": reply, "latency_s": lat})
            if done % 30 == 0 or done == len(jobs):
                print(f"  [{arm_prefix}] {done}/{len(jobs)}", flush=True)

    out_path = ROOT / f"data/eval/generations/{arm_prefix}_seed42.json"
    out_path.write_text(json.dumps({"model": MODEL, "lora": "", "arm_prefix": arm_prefix, "seed": 42, "eval_file": eval_file, "outputs": outputs}, indent=2, ensure_ascii=False))
    print(f"Saved {len(outputs)} generations -> {out_path}")


if __name__ == "__main__":
    key = os.environ["OPENROUTER_API_KEY"]
    run_file("data/eval/rbac_eval.jsonl", ["rag", "grep"], "gpt62_rbac", key)
    run_file("data/eval/fresh_seed2026.jsonl", ["rag", "grep"], "gpt62_fresh", key)
    run_file("data/eval/instinct_hard_eval.jsonl", ["rag"], "gpt62_instinct", key)
