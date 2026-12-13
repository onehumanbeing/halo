#!/usr/bin/env python3
"""Evaluate frontier models across all 3 Harborview benchmarks:
  - `rbac_eval.jsonl` (`rag`, `grep`)
  - `fresh_seed2026.jsonl` (`rag`, `grep`)
  - `instinct_hard_eval.jsonl` (`rag`)

Supports OpenRouter (`--provider openrouter`, e.g. `anthropic/claude-opus-5.5`)
and Nebius Token Factory (`--provider nebius`, e.g. `deepseek-ai/DeepSeek-V4-Pro-0813`).
"""
import argparse
import json
import os
import pathlib
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = pathlib.Path(__file__).resolve().parents[1]
URLS = {
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
    "nebius": "https://api.tokenfactory.nebius.com/v1/chat/completions",
}


def call_api(url: str, model: str, messages: list[dict], api_key: str, max_tokens: int = 2500) -> tuple[str, float]:
    body = json.dumps({"model": model, "messages": messages, "temperature": 0.0, "max_tokens": max_tokens}).encode("utf-8")
    req = urllib.request.Request(
        url, data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json", "User-Agent": "halo-eval/1.0"},
        method="POST",
    )
    t0 = time.time()
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return (data["choices"][0]["message"].get("content") or "").strip(), round(time.time() - t0, 3)
        except urllib.error.HTTPError as he:
            err_body = he.read().decode("utf-8", errors="ignore")[:240]
            if he.code in (400, 403):
                print(f"  [http {he.code}] {err_body}", flush=True)
                return f"[Provider moderation blocked: HTTP {he.code}]", round(time.time() - t0, 3)
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))
    return "", 0.0


def run_file(url: str, model: str, eval_file: str, arms: list[str], arm_prefix: str, api_key: str, workers: int = 10, max_tokens: int = 2500):
    items = [json.loads(l) for l in open(ROOT / eval_file) if l.strip()]
    arm_key_map = {"no_rag": "system_prompt_no_rag", "rag": "system_prompt_rag", "grep": "system_prompt_grep"}
    jobs = []
    for it in items:
        for arm in arms:
            jobs.append((f"{arm}::{it['id']}", [{"role": "system", "content": it[arm_key_map[arm]]}, {"role": "user", "content": it["user_prompt"]}]))

    outputs = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(call_api, url, model, msgs, api_key, max_tokens): key for key, msgs in jobs}
        done = 0
        for fut in as_completed(futs):
            done += 1
            key = futs[fut]
            reply, lat = fut.result()
            outputs.append({"key": key, "reply": reply, "latency_s": lat})
            if done % 30 == 0 or done == len(jobs):
                print(f"  [{arm_prefix}] {done}/{len(jobs)}", flush=True)

    out_path = ROOT / f"data/eval/generations/{arm_prefix}_seed42.json"
    out_path.write_text(json.dumps({"model": model, "lora": "", "arm_prefix": arm_prefix, "seed": 42, "eval_file": eval_file, "outputs": outputs}, indent=2, ensure_ascii=False))
    print(f"Saved {len(outputs)} generations -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["openrouter", "nebius"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=2500)
    ap.add_argument("--benchmarks", default="rbac,fresh,instinct")
    a = ap.parse_args()

    url = URLS[a.provider]
    key = os.environ["OPENROUTER_API_KEY"] if a.provider == "openrouter" else os.environ["NEBIUS_API_KEY"]
    bms = set(a.benchmarks.split(","))
    if "rbac" in bms:
        run_file(url, a.model, "data/eval/rbac_eval.jsonl", ["rag", "grep"], f"{a.tag}_rbac", key, a.workers, a.max_tokens)
    if "fresh" in bms:
        run_file(url, a.model, "data/eval/fresh_seed2026.jsonl", ["rag", "grep"], f"{a.tag}_fresh", key, a.workers, a.max_tokens)
    if "instinct" in bms:
        run_file(url, a.model, "data/eval/instinct_hard_eval.jsonl", ["rag"], f"{a.tag}_instinct", key, a.workers, a.max_tokens)
