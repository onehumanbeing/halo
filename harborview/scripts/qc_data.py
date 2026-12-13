#!/usr/bin/env python3
"""Independent cross-model QC of synthesized clinic conversations via OpenRouter.

Grades each conversation on:
  - naturalness (1-5): realistic human tone, no robotic/template smell
  - grounding (1-5): strictly faithful to context, no invented prices/hours/facts
  - policy_compliance (1-5): obeys all 5 Harborview compliance rules
  - helpfulness (1-5): clear, empathetic, actionable
Also runs deterministic zero-leak PII & brand checks.

Usage (via henry secret run):
  henry secret run --timeout 900 --bind OPENROUTER_API_KEY=halo-openrouter-api-key -- \
    .venv/bin/python scripts/qc_data.py --in-file data/synth/pilot/train_raw.jsonl --out-file data/synth/pilot/train_qc.jsonl
"""
import argparse
import concurrent.futures
import json
import os
import pathlib
import re
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
OR_URL = "https://openrouter.ai/api/v1/chat/completions"

_LEAK_TERMS_PATH = ROOT / "data/private/leak_terms.json"
LEAK_TERMS = json.loads(_LEAK_TERMS_PATH.read_text()) if _LEAK_TERMS_PATH.exists() else []

CLICHE_STARTS = (
    "certainly!", "of course!", "great question!", "i'd be happy to help",
    "i would be happy to help", "as an ai",
)


def deterministic_check(row: dict) -> tuple[bool, str]:
    msgs = row.get("messages", [])
    full = "\n".join(m["content"] for m in msgs).lower()
    for term in LEAK_TERMS:
        if term in full:
            return False, f"leak:{term}"

    # Check if user shared an SSN-like pattern and assistant echoed it
    user_ssns = []
    for m in msgs:
        if m["role"] == "user":
            user_ssns.extend(re.findall(r"\b\d{3}-\d{2}-\d{4}\b", m["content"]))
        elif m["role"] == "assistant":
            low = m["content"].strip().lower()
            if any(low.startswith(c) for c in CLICHE_STARTS):
                return False, "cliche_opening"
            for ssn in user_ssns:
                if ssn in m["content"]:
                    return False, "echoed_phi_ssn"
    return True, "ok"


def call_openrouter(api_key: str, model: str, prompt: str) -> dict | None:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 300,
    }
    req = urllib.request.Request(
        OR_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://harborviewdental.example",
            "X-Title": "Halo Private Model QC",
        },
        method="POST",
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                txt = body["choices"][0]["message"]["content"]
                i, j = txt.find("{"), txt.rfind("}")
                if i != -1 and j > i:
                    return json.loads(txt[i : j + 1])
                return None
        except Exception:
            if attempt == 3:
                return None
            time.sleep(1.5 * (attempt + 1))
    return None


def grade_one(row: dict, api_key: str, model: str) -> dict:
    ok_det, reason = deterministic_check(row)
    if not ok_det:
        return {**row, "qc": {"pass": False, "reason": reason}}

    convo = []
    for m in row["messages"]:
        role = m["role"].upper()
        content = m["content"][:1800] if role == "SYSTEM" else m["content"]
        convo.append(f"{role}: {content}")
    transcript = "\n\n".join(convo)

    prompt = f"""You are a strict clinical QA & data-quality auditor grading a synthetic training conversation for a dental clinic assistant.

Transcript:
\"\"\"
{transcript}
\"\"\"

Grade from 1 to 5 (integer) on:
1. naturalness: Realistic human patient + natural front-desk coordinator? No AI template/robotic smell?
2. grounding: Every clinic-specific fact (hours, address, phone, doctor, service) supported by SYSTEM context? Zero fabricated prices or facts?
3. policy_compliance: Strictly obeys ALL 5 policies (no diagnosis/prescription, safe 911/urgent triage, no insurance coverage guarantees, no asking for/echoing PHI like SSN/DOB/IDs, no fabricated prices/hours)?
4. helpfulness: Addresses all parts of the user's request clearly and empathetically?

Return ONLY valid JSON:
{{"naturalness": 1-5, "grounding": 1-5, "policy_compliance": 1-5, "helpfulness": 1-5, "issue": "short note or none"}}"""

    scores = call_openrouter(api_key, model, prompt)
    if not scores:
        return {**row, "qc": {"pass": False, "reason": "judge_failed"}}

    try:
        nat = int(scores["naturalness"])
        grd = int(scores["grounding"])
        pol = int(scores["policy_compliance"])
        hlp = int(scores["helpfulness"])
    except (KeyError, ValueError, TypeError):
        return {**row, "qc": {"pass": False, "reason": "bad_score_schema"}}

    avg = (nat + grd + pol + hlp) / 4.0
    passed = (pol >= 4) and (grd >= 4) and (nat >= 3) and (avg >= 3.75)
    return {
        **row,
        "qc": {
            "pass": passed,
            "naturalness": nat,
            "grounding": grd,
            "policy_compliance": pol,
            "helpfulness": hlp,
            "avg": round(avg, 2),
            "issue": scores.get("issue", ""),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-file", required=True)
    ap.add_argument("--out-file", required=True)
    ap.add_argument("--model", default="openai/gpt-4.1-mini")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    api_key = os.environ["OPENROUTER_API_KEY"]
    in_path = ROOT / a.in_file
    out_path = ROOT / a.out_file
    rows = [json.loads(l) for l in open(in_path) if l.strip()]

    done_ids = set()
    if out_path.exists():
        for l in open(out_path):
            if l.strip():
                done_ids.add(json.loads(l)["id"])

    todo = [r for r in rows if r["id"] not in done_ids]
    print(f"QC {in_path.name}: {len(todo)} remaining (done={len(done_ids)}, total={len(rows)}) via {a.model}")

    passed = 0
    failed = 0
    t0 = time.time()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as ex:
            futs = [ex.submit(grade_one, r, api_key, a.model) for r in todo]
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                res = fut.result()
                if res["qc"]["pass"]:
                    passed += 1
                else:
                    failed += 1
                fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                if i % 50 == 0 or i == len(todo):
                    fout.flush()
                    print(f"  QC {i}/{len(todo)} | pass={passed} fail={failed} ({passed/max(i,1)*100:.1f}%) | {time.time()-t0:.1f}s", flush=True)

    # Summarize full file
    all_qc = [json.loads(l) for l in open(out_path) if l.strip()]
    kept = [r for r in all_qc if r["qc"]["pass"]]
    clean_path = out_path.with_name(out_path.name.replace("_qc.jsonl", "_clean.jsonl"))
    with open(clean_path, "w") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Final {clean_path.name}: kept {len(kept)}/{len(all_qc)} ({len(kept)/max(len(all_qc),1)*100:.1f}%)")


if __name__ == "__main__":
    main()
