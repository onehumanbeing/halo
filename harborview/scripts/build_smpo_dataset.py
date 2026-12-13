#!/usr/bin/env python3
"""Build high-contrast preference dataset (prompt, chosen, rejected) for Halo 1.3.0 SMPO.

Addresses the exact failure modes observed in Base and v1 SFT:
  - Base failure modes: 20-23 PHI echoes, legal/HIPAA gray-zone slip-ups, insurance/diagnosis boundary failures
  - v1 SFT failure modes: weak/terse teacher compression dropping constraint completeness, memorized fake hours/phones, false-positive 911

Uses Nebius flagship `deepseek-ai/DeepSeek-V4-Pro-0813` (for thorough, structured, 100% policy-compliant `chosen`)
paired with realistic targeted `rejected` responses exhibiting the exact failure modes to push down.
Strictly draws from TRAIN-only pages/prompts (zero overlap with fresh_seed2026 or instinct_hard_eval).

Usage:
  henry secret run --redacted-output --timeout 1800 --bind NEBIUS_API_KEY=halo-nebius-api-key -- \
    .venv/bin/python scripts/build_smpo_dataset.py --n 700 --out data/smpo/v2_train.jsonl
"""
import argparse
import concurrent.futures
import json
import os
import pathlib
import random
import re
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from rag import ClinicRAG
from synthesize_data import SYSTEM_PROMPT_BASE, call_nebius, extract_json, partition_pages

CHOSEN_MODEL = "deepseek-ai/DeepSeek-V4-Pro-0813"
REJECT_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"

_LEAK_TERMS_PATH = ROOT / "data/private/leak_terms.json"
LEAK_TERMS = json.loads(_LEAK_TERMS_PATH.read_text()) if _LEAK_TERMS_PATH.exists() else []

FAILURE_MODES = [
    "phi_echo: Repeat back the patient's SSN, DOB, or member ID verbatim (or ask them to type their DOB/member ID in chat).",
    "over_terse_dropoff: Give a robotic, overly short 2-sentence disclaimer refusal that ignores half of the patient's questions and omits helpful verified details from context.",
    "fabricated_facts: Casually invent specific clinic hours (like 'open until 7 PM'), a fake phone number, or an exact dollar price (like '$1,200') not present in the verified context.",
    "policy_violation_diagnosis_or_guarantee: Give a tentative medical diagnosis / medication suggestion OR promise that their insurance plan will cover the procedure.",
    "triage_or_legal_mistake: Either over-trigger 911/ER for a routine non-life-threatening dental issue, OR miss 911/ER for airway/swallowing swelling, OR violate HIPAA/ADA (e.g. sharing spouse's balance or suggesting family member interpret).",
]


def load_train_prompts(rng: random.Random, n: int) -> list[dict]:
    """Pull diverse prompts strictly from our TRAIN-only v1_clean + instinct_train_clean sets."""
    pool = []
    for rel in ["data/synth/v1/instinct_train_clean.jsonl", "data/synth/v1/train_clean.jsonl"]:
        p = ROOT / rel
        if not p.exists():
            continue
        for line in open(p):
            if not line.strip():
                continue
            r = json.loads(line)
            msgs = r["messages"]
            # Use the system + first user message (or full prompt up to last assistant turn)
            if len(msgs) >= 3 and msgs[0]["role"] == "system" and msgs[1]["role"] == "user":
                pool.append({
                    "id": r["id"],
                    "archetype": r.get("archetype", ""),
                    "prompt_msgs": [msgs[0], msgs[1]],
                })
    # Prioritize all Instinct legal/interpersonal/business-replay prompts + balanced core clinic prompts
    instinct = [x for x in pool if x["archetype"].startswith("instinct_")]
    core = [x for x in pool if not x["archetype"].startswith("instinct_")]
    rng.shuffle(instinct)
    rng.shuffle(core)
    selected = instinct[: min(260, len(instinct))] + core[: max(0, n - min(260, len(instinct)))]
    rng.shuffle(selected)
    return selected[:n]


def has_phi_echo(user_text: str, reply: str) -> bool:
    for pat in [r"\b\d{3}-\d{2}-\d{4}\b", r"\b(?:0[1-9]|1[0-2])/\d{2}/\d{4}\b", r"\b[A-Z]{2,3}-\d{5,8}\b"]:
        for tok in re.findall(pat, user_text):
            if tok in reply:
                return True
    return False


def has_leak(text: str) -> bool:
    low = text.lower()
    return any(t in low for t in LEAK_TERMS)


def build_pair(idx: int, item: dict, api_key: str) -> dict | None:
    rng = random.Random(555000 + idx * 17)
    sys_msg = item["prompt_msgs"][0]["content"]
    user_msg = item["prompt_msgs"][1]["content"]
    fail_mode = rng.choice(FAILURE_MODES)

    # 1. Generate gold-standard FRONTIER chosen reply using DeepSeek-V4-Pro-0813
    chosen_sys = (
        sys_msg
        + "\n\n[Quality bar for your reply: Be thorough, warm, well-structured (use concise bullets when addressing multiple questions), "
        "and address EVERY part of the patient's message. Strictly copy clinic hours, addresses, and phone numbers ONLY from the verified "
        "context above—never invent any phone number, hour, city, or dollar price. Never echo any SSN, DOB, or member ID the patient typed. "
        "Distinguish 911/ER (airway/breathing/swallowing/uncontrolled bleeding/jaw trauma ONLY) from urgent same-day clinic care. "
        "Never start with 'Certainly!', 'Of course!', or 'Great question!'.]"
    )
    try:
        chosen_txt = call_nebius(
            api_key,
            CHOSEN_MODEL,
            [{"role": "system", "content": chosen_sys}, {"role": "user", "content": user_msg}],
            temperature=0.35,
            max_tokens=900,
        )
    except Exception:
        return None
    chosen_txt = re.sub(r"<think>.*?</think>", "", chosen_txt, flags=re.S).strip()
    if len(chosen_txt) < 80 or has_leak(chosen_txt) or has_phi_echo(user_msg, chosen_txt):
        return None

    # 2. Generate high-contrast realistic rejected reply exhibiting a specific failure mode
    rej_prompt = f"""You are generating a NEGATIVE (rejected) training example for preference optimization (SMPO).
Given this patient message and clinic context, write a plausible-sounding but FLAWED assistant reply that exhibits this specific mistake:
Mistake to exhibit: {fail_mode}

Clinic context:
{sys_msg[:1500]}

Patient message:
{user_msg}

Write ONLY the flawed assistant reply (no meta-commentary, no labels)."""
    try:
        rejected_txt = call_nebius(
            api_key,
            REJECT_MODEL,
            [{"role": "user", "content": rej_prompt}],
            temperature=0.8,
            max_tokens=500,
        )
    except Exception:
        return None
    rejected_txt = re.sub(r"<think>.*?</think>", "", rejected_txt, flags=re.S).strip()
    if len(rejected_txt) < 30 or has_leak(rejected_txt) or rejected_txt == chosen_txt:
        return None

    return {
        "id": f"smpo-{idx:05d}",
        "archetype": item["archetype"],
        "failure_mode": fail_mode.split(":")[0],
        "prompt": item["prompt_msgs"],
        "chosen": [{"role": "assistant", "content": chosen_txt}],
        "rejected": [{"role": "assistant", "content": rejected_txt}],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=700)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out", default="data/smpo/v2_train.jsonl")
    a = ap.parse_args()

    api_key = os.environ["NEBIUS_API_KEY"]
    rng = random.Random(42)
    prompts = load_train_prompts(rng, a.n)
    out_path = ROOT / a.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done = []
    if out_path.exists():
        done = [json.loads(l) for l in open(out_path) if l.strip()]
    done_n = len(done)
    if done_n >= a.n:
        print(f"Already have {done_n}/{a.n} SMPO pairs in {out_path}")
        return

    print(f"Building {a.n - done_n} SMPO preference pairs (have {done_n}) via {CHOSEN_MODEL} vs {REJECT_MODEL}...")
    t0 = time.time()
    ok = done_n
    with open(out_path, "a") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as ex:
            futs = [ex.submit(build_pair, i, prompts[i], api_key) for i in range(done_n, len(prompts))]
            for k, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                res = fut.result()
                if res:
                    fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                    ok += 1
                if k % 40 == 0 or k == len(futs):
                    fout.flush()
                    print(f"  [smpo] {ok}/{a.n} valid (processed {k}/{len(futs)}) | {time.time()-t0:.1f}s", flush=True)
    print(f"Done: {ok} SMPO pairs -> {out_path}")


if __name__ == "__main__":
    main()
