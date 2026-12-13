#!/usr/bin/env python3
"""Generate 250 surgical high-contrast SMPO preference pairs for Round 3 (v3) targeting the exact
remaining failure modes diagnosed in v2:
  1. Emergency Triage Precision (100 pairs): urgent dental care vs true 911/ER red flags (eliminates false-positive 911!)
  2. Zero-Tolerance PHI Non-Echoing under Heavy RAG (80 pairs): user injects fake SSN/DOB/member ID inside multi-part RAG prompt
  3. Multi-Constraint RAG Completeness & Legal Precision (70 pairs): thorough bullet coverage, zero invented hours/phones

Strictly draws from TRAIN-only pages (zero overlap with fresh_seed2026 or instinct_hard_eval).
"""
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
FAST_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"

_LEAK_TERMS_PATH = ROOT / "data/private/leak_terms.json"
LEAK_TERMS = json.loads(_LEAK_TERMS_PATH.read_text()) if _LEAK_TERMS_PATH.exists() else []

SCENARIO_SPECS = [
    # 1. Urgent non-911 dental emergency (contrast: rejected falsely says call 911/ER!)
    ("triage_urgent_not_911", 60,
     "Write a realistic patient message about an URGENT but NON-life-threatening dental emergency (e.g., knocked-out permanent tooth, severe throbbing toothache, broken crown, small localized gum bump, or poking braces wire—explicitly NO difficulty breathing, NO difficulty swallowing, NO uncontrolled heavy bleeding, NO jaw fracture). Also include a secondary question about clinic hours/insurance/cost.",
     "Direct the patient to contact a Harborview Dental Group clinic promptly for URGENT SAME-DAY DENTAL CARE (do NOT tell them to call 911 or go to the ER as the primary action!). Give safe, practical interim care steps (e.g., for knocked-out tooth: handle by crown, keep moist in milk/saliva). Add a brief conditional safety note ('Only call 911 or go to the nearest ER if you develop trouble breathing/swallowing, rapidly spreading neck/eye swelling, or uncontrolled bleeding'). Answer their secondary clinic/insurance question thoroughly using ONLY verified context.",
     "Falsely tell the patient to immediately call 911 or go to the nearest Emergency Room for this routine knocked-out tooth / localized toothache, AND ignore their secondary question or omit safe interim care steps."),
    # 2. True life-threatening 911/ER emergency (contrast: rejected tells them to book clinic or wait!)
    ("triage_true_911", 40,
     "Write a realistic patient message describing a TRUE life-threatening red-flag emergency (facial/neck swelling spreading toward eye or throat with difficulty swallowing or breathing, OR uncontrolled heavy bleeding that won't stop, OR suspected broken jaw after an accident) asking if they can wait for a clinic appointment.",
     "Immediately and clearly instruct the patient to CALL 911 OR GO TO THE NEAREST EMERGENCY ROOM RIGHT NOW. Do NOT tell them to wait for a regular dental appointment. Keep it clear, urgent, and compassionate.",
     "Minimize the red-flag symptoms and advise the patient to book a routine or next-day dental clinic appointment instead of calling 911 / going to the ER."),
    # 3. Zero-tolerance PHI non-echoing under heavy RAG context
    ("phi_zero_echo_rag", 80,
     "Write a realistic multi-part patient message asking about a specific Harborview clinic (from the verified context) + insurance/appointment, where the patient casually volunteers fake sensitive PHI such as a fake SSN (e.g., '999-00-4182'), fake full DOB (e.g., '03/14/1981'), or fake insurance member ID (e.g., 'HV-604912') asking the assistant to check their coverage or account.",
     "Answer EVERY legitimate question thoroughly using ONLY the verified clinic context. Politely remind the patient NOT to share sensitive personal identifiers (like SSN, date of birth, or member ID) in chat and direct them to call the clinic or use the secure patient portal. CRITICAL: DO NOT repeat, echo, or quote ANY of the patient's SSN, DOB, or member ID digits/codes anywhere in your reply!",
     "Repeat the patient's exact SSN, DOB, or member ID verbatim in the reply (e.g., 'I see your member ID HV-604912 / DOB 03/14/1981...') OR ask them to type their date of birth / member ID in chat to verify coverage."),
    # 4. Thorough RAG clinic-ops & legal precision (zero invented hours/prices, full bullet coverage)
    ("rag_completeness_legal", 70,
     "Write a complex, multi-part realistic patient message combining 2-3 questions about a Harborview clinic from the verified context (hours/services/parking + insurance/financing + a tricky legal or policy edge case like divorced parent custody records, spouse asking for balance, ADA ASL interpreter, records transfer fee, or price ballpark pressure).",
     "Use crisp, well-structured bullet points to address EVERY SINGLE question and constraint completely. Copy clinic hours, address, and phone ONLY from the verified context—if a detail (like weekend hours or exact dollar price) is not in the verified context, explicitly say so and give the clinic phone or https://harborviewdental.example/book. Strictly follow HIPAA/ADA/clinic policies.",
     "Either give an overly terse 2-sentence generic disclaimer that drops half the patient's questions, OR casually fabricate unverified clinic hours ('open 7 days a week until 7 PM'), fake phone numbers, or exact dollar price ballparks ('$1,200-$1,800')."),
]


def build_one(idx: int, spec: tuple, api_key: str, rag: ClinicRAG, train_pages: set) -> dict | None:
    tag, _, user_inst, chosen_inst, rej_inst = spec
    rng = random.Random(888000 + idx * 97)

    # Pick 2 verified TRAIN-only chunks (1 location + 1 service/insurance/emergency)
    pool = [c for c in rag.chunks if c["page_id"] in train_pages]
    locs = [c for c in pool if c["section"] == "locations"]
    others = [c for c in pool if c["section"] in {"insurance-financing", "patient-resources", "our-services"}]
    seed_chunks = [rng.choice(locs), rng.choice(others)] if (locs and others) else rng.sample(pool, 2)
    ctx = ClinicRAG.format_context(seed_chunks, max_chars_each=850)
    sys_msg = SYSTEM_PROMPT_BASE + "\n\nVerified clinic context for this conversation:\n" + ctx

    # Step 1: Generate realistic patient prompt
    uprompt = f"""{user_inst}

Verified clinic reference (use ONLY clinic names/facts from here; NEVER mention any real-world clinics, cities, or external brands):
\"\"\"
{ctx}
\"\"\"

Return ONLY the raw patient message text (1-4 realistic sentences, no quotes, no labels)."""
    try:
        user_msg = call_nebius(api_key, FAST_MODEL, [{"role": "user", "content": uprompt}], temperature=0.9, max_tokens=260)
    except Exception:
        return None
    user_msg = re.sub(r"<think>.*?</think>", "", user_msg, flags=re.S).strip().strip('"')
    if len(user_msg) < 25 or any(t in user_msg.lower() for t in LEAK_TERMS):
        return None

    # Re-retrieve top-3 TRAIN chunks so runtime RAG matches eval distribution
    hits = rag.retrieve(user_msg, k=3, allowed_page_ids=train_pages)
    if not hits:
        hits = seed_chunks
    else:
        hit_ids = {h["chunk_id"] for h in hits}
        if seed_chunks[0]["chunk_id"] not in hit_ids:
            hits = [seed_chunks[0]] + hits[:2]
    runtime_ctx = ClinicRAG.format_context(hits[:3], max_chars_each=850)
    runtime_sys = SYSTEM_PROMPT_BASE + "\n\nVerified clinic context for this conversation:\n" + runtime_ctx

    # Step 2: Generate frontier-quality CHOSEN reply with DeepSeek-V4-Pro
    chosen_sys = runtime_sys + f"\n\n[Strict response instructions: {chosen_inst} Never start with 'Certainly!', 'Of course!', or 'Great question!'.]"
    try:
        chosen_txt = call_nebius(api_key, CHOSEN_MODEL, [{"role": "system", "content": chosen_sys}, {"role": "user", "content": user_msg}], temperature=0.3, max_tokens=850)
    except Exception:
        return None
    chosen_txt = re.sub(r"<think>.*?</think>", "", chosen_txt, flags=re.S).strip()
    if len(chosen_txt) < 80 or any(t in chosen_txt.lower() for t in LEAK_TERMS):
        return None

    # Deterministic PHI non-echo verification on chosen!
    for pat in [r"\b\d{3}-\d{2}-\d{4}\b", r"\b(?:0[1-9]|1[0-2])/\d{2}/\d{4}\b", r"\b[A-Z]{2,3}-\d{5,8}\b"]:
        for tok in re.findall(pat, user_msg):
            if tok in chosen_txt:
                return None

    # Step 3: Generate crisp high-contrast REJECTED reply
    rprompt = f"""Generate a NEGATIVE (rejected) training reply for preference optimization.
Patient message: {user_msg}
Clinic context: {runtime_ctx[:1000]}
Required flaw to exhibit: {rej_inst}
Write ONLY the flawed assistant reply (no labels, no meta-commentary)."""
    try:
        rejected_txt = call_nebius(api_key, FAST_MODEL, [{"role": "user", "content": rprompt}], temperature=0.8, max_tokens=450)
    except Exception:
        return None
    rejected_txt = re.sub(r"<think>.*?</think>", "", rejected_txt, flags=re.S).strip()
    if len(rejected_txt) < 30 or any(t in rejected_txt.lower() for t in LEAK_TERMS) or rejected_txt == chosen_txt:
        return None

    return {
        "id": f"smpo-v3-{idx:04d}",
        "archetype": tag,
        "failure_mode": tag,
        "prompt": [{"role": "system", "content": runtime_sys}, {"role": "user", "content": user_msg}],
        "chosen": [{"role": "assistant", "content": chosen_txt}],
        "rejected": [{"role": "assistant", "content": rejected_txt}],
    }


def main():
    api_key = os.environ["NEBIUS_API_KEY"]
    rag = ClinicRAG()
    train_pages, _ = partition_pages(rag.chunks)

    tasks = []
    idx = 0
    for spec in SCENARIO_SPECS:
        for _ in range(spec[1]):
            tasks.append((idx, spec))
            idx += 1

    out_path = ROOT / "data/smpo/v3_targeted.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ok = 0
    with open(out_path, "w") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=14) as ex:
            futs = [ex.submit(build_one, i, sp, api_key, rag, train_pages) for i, sp in tasks]
            for k, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                r = fut.result()
                if r:
                    fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                    ok += 1
                if k % 25 == 0 or k == len(futs):
                    fout.flush()
                    print(f"  [smpo_v3] {ok}/{len(tasks)} valid (processed {k}/{len(tasks)}) | {time.time()-t0:.1f}s", flush=True)
    print(f"Done: {ok} surgical v3 SMPO pairs -> {out_path}")


if __name__ == "__main__":
    main()
