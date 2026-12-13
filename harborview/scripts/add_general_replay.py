#!/usr/bin/env python3
"""Generate 160 diverse general-capability replay samples (math, reasoning, instruction-following, JSON/tools)
via Nebius so domain fine-tuning causes zero general-capability regression.
"""
import concurrent.futures
import json
import os
import pathlib
import random
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from synthesize_data import TEACHER_MODELS, call_nebius, extract_json

CATEGORIES = [
    ("math_word_problem", "Create a crisp, practical word problem involving arithmetic, percentages, ratios, or unit conversions, and solve it step-by-step with the exact final answer."),
    ("instruction_following", "Create a strict formatting instruction prompt (e.g., exact bullet count, exact word/sentence limit, specific markdown table, or forbidden letter constraint) and an assistant reply that obeys every single constraint perfectly."),
    ("structured_json_tool", "Create a realistic developer or analyst request asking for clean structured JSON output or a tool-call plan, and an assistant reply with valid, concise JSON."),
    ("logical_reasoning", "Create a short deductive reasoning, scheduling, or commonsense science/history question and a clear, accurate, concise answer."),
]


def gen_one(idx: int, api_key: str) -> dict | None:
    rng = random.Random(90000 + idx * 131)
    cat, desc = rng.choice(CATEGORIES)
    model = TEACHER_MODELS[idx % len(TEACHER_MODELS)]
    prompt = f"""Generate ONE high-quality general-capability training example (1 user turn + 1 assistant turn).
Category: {cat}
Instruction: {desc}
Rules:
- Completely unrelated to dentistry or dental clinics.
- No clichés like "Certainly!" or "Great question!".
- Verify your math/constraints are 100% correct before returning.

Return ONLY valid JSON:
{{"user": "...", "assistant": "..."}}"""
    try:
        raw = call_nebius(api_key, model, [{"role": "user", "content": prompt}], temperature=0.85, max_tokens=900)
    except Exception:
        return None
    p = extract_json(raw)
    if not p or not isinstance(p.get("user"), str) or not isinstance(p.get("assistant"), str):
        return None
    if len(p["user"].strip()) < 10 or len(p["assistant"].strip()) < 10:
        return None
    return {
        "id": f"replay-{idx:04d}",
        "archetype": f"general_replay_{cat}",
        "use_rag": False,
        "messages": [
            {"role": "system", "content": "You are a helpful, accurate, and concise assistant."},
            {"role": "user", "content": p["user"].strip()},
            {"role": "assistant", "content": p["assistant"].strip()},
        ],
    }


def main():
    api_key = os.environ["NEBIUS_API_KEY"]
    out_path = ROOT / "data/synth/v1/general_replay.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    target = 160
    rows = []
    if out_path.exists():
        rows = [json.loads(l) for l in open(out_path) if l.strip()]
    if len(rows) >= target:
        print(f"Already have {len(rows)} replay samples")
        return
    t0 = time.time()
    next_i = len(rows)
    with open(out_path, "a") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            while len(rows) < target:
                need = target - len(rows)
                batch = min(24, int(need * 1.2) + 2)
                futs = [ex.submit(gen_one, next_i + k, api_key) for k in range(batch)]
                next_i += batch
                for fut in concurrent.futures.as_completed(futs):
                    r = fut.result()
                    if r and len(rows) < target:
                        r["id"] = f"replay-{len(rows):04d}"
                        rows.append(r)
                        fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                fout.flush()
                print(f"[general_replay] {len(rows)}/{target} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
