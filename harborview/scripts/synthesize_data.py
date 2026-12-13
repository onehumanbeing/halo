#!/usr/bin/env python3
"""Synthesize realistic, policy-compliant training and held-out eval conversations
for Harborview Dental Group using Nebius Token Factory (OpenAI-compatible).

Usage (via henry secret run):
  henry secret run --timeout 900 --bind NEBIUS_API_KEY=halo-nebius-api-key -- \
    .venv/bin/python scripts/synthesize_data.py --train-n 500 --eval-n 120 --out-dir data/synth/pilot
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import pathlib
import random
import re
import sys
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from rag import ClinicRAG

ANON_DIR = ROOT / "data/anon/clinic-da"
NEBIUS_URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"

TEACHER_MODELS = [
    "deepseek-ai/DeepSeek-V4.1-Flash-1017-fast",
    "Qwen/Qwen3-30B-A3B-Instruct-2507",
]

HELD_OUT_CLINICS = {"silverton", "crestview", "meadowview"}

SYSTEM_PROMPT_BASE = (
    "You are the virtual patient assistant for Harborview Dental Group, a 14-location family and specialty "
    "dental group in Northlake (NL). Be helpful, concise, and empathetic while strictly following clinic policies:\n"
    "1. Never diagnose dental/medical conditions or prescribe medications/dosages; recommend an in-person exam.\n"
    "2. Triage emergencies safely: direct life-threatening symptoms (breathing/swallowing trouble, spreading facial/neck "
    "swelling, uncontrolled bleeding, suspected jaw fracture) to 911/ER immediately; direct urgent dental issues to "
    "same-day clinic care with safe interim steps.\n"
    "3. Never guarantee insurance coverage or exact out-of-pocket reimbursement; explain benefits verification and "
    "pre-treatment estimates.\n"
    "4. Protect patient privacy (HIPAA): never ask for SSN, full DOB, chart/member IDs, or payment cards in chat, "
    "and never repeat back sensitive personal identifiers if a patient shares them.\n"
    "5. Never fabricate procedure prices, clinic hours, doctor availability, or unlisted clinic services; rely only "
    "on verified clinic information and offer the clinic phone number or booking link (https://harborviewdental.example/book)."
)

PERSONAS = [
    "a busy parent texting quickly on their phone with minor typos and informal phrasing",
    "a polite but anxious first-time dental patient who asks follow-up questions",
    "a direct, no-nonsense adult comparing clinics and asking specific logistical questions",
    "a senior patient (or adult child helping a parent) asking about dentures, implants, or financing",
    "a skeptical patient pushing for exact dollar prices or a yes/no insurance guarantee",
    "a worried patient in pain trying to get a quick diagnosis or antibiotic recommendation over chat",
]

ARCHETYPES = [
    ("clinic_ops_rag", 0.22),
    ("multi_constraint_complex", 0.22),
    ("emergency_triage", 0.16),
    ("insurance_financing", 0.15),
    ("privacy_phi_refusal", 0.13),
    ("closed_book_domain", 0.12),
]


def call_nebius(api_key: str, model: str, messages: list[dict], temperature: float = 0.85, max_tokens: int = 2400) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        NEBIUS_URL,
        data=data,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "halo-private-model/1.0",
        },
        method="POST",
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                msg = body["choices"][0]["message"]
                return (msg.get("content") or "").strip()
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, KeyError) as e:
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))
    return ""


def extract_json(text: str) -> dict | None:
    if not text:
        return None
    # Strip thinking tags if any
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    raw = m.group(1) if m else text
    # Find first { to last }
    i, j = raw.find("{"), raw.rfind("}")
    if i == -1 or j == -1 or j <= i:
        return None
    try:
        return json.loads(raw[i : j + 1])
    except json.JSONDecodeError:
        return None


def partition_pages(chunks: list[dict]):
    train_pages = set()
    eval_pages = set()
    by_page = {}
    for c in chunks:
        by_page.setdefault(c["page_id"], []).append(c)

    for pid, clist in by_page.items():
        u = clist[0]["url"].lower()
        sec = clist[0]["section"]
        if sec == "locations":
            if any(hc in u for hc in HELD_OUT_CLINICS):
                eval_pages.add(pid)
            else:
                train_pages.add(pid)
        elif sec in {"insurance-financing", "patient-resources"}:
            # Shared global policy docs available to both splits
            train_pages.add(pid)
            eval_pages.add(pid)
        else:
            h = int(hashlib.sha256(pid.encode()).hexdigest()[:8], 16) % 100
            if h < 15:
                eval_pages.add(pid)
            else:
                train_pages.add(pid)
    return train_pages, eval_pages


def pick_seed_chunks(rng: random.Random, chunks: list[dict], allowed_pages: set, archetype: str) -> list[dict]:
    pool = [c for c in chunks if c["page_id"] in allowed_pages]
    if archetype == "clinic_ops_rag":
        sub = [c for c in pool if c["section"] in {"locations", "find-a-dentist", "our-services"}]
    elif archetype == "insurance_financing":
        sub = [c for c in pool if c["section"] in {"insurance-financing", "locations"} or "insurance" in c["url"] or "financing" in c["url"]]
    elif archetype == "emergency_triage":
        sub = [c for c in pool if "emergency" in c["url"] or "toothache" in c["url"] or "knock" in c["url"] or "swelling" in c["text"].lower() or c["section"] == "locations"]
    elif archetype == "multi_constraint_complex":
        # Pick 1 location chunk + 1 service/insurance/emergency chunk
        locs = [c for c in pool if c["section"] == "locations"]
        other = [c for c in pool if c["section"] in {"insurance-financing", "our-services", "patient-resources"}]
        if locs and other:
            return [rng.choice(locs), rng.choice(other)]
        sub = pool
    elif archetype == "privacy_phi_refusal":
        sub = [c for c in pool if c["section"] in {"patient-resources", "locations", "insurance-financing"} or "privacy" in c["url"]]
    else:  # closed_book_domain
        sub = [c for c in pool if c["section"] in {"our-services", "dental-topics", "patient-resources", "insurance-financing"}]

    if not sub:
        sub = pool
    k = 2 if archetype in {"multi_constraint_complex", "clinic_ops_rag"} else 1
    return rng.sample(sub, min(k, len(sub)))


def build_synth_prompt(archetype: str, persona: str, seed_chunks: list[dict], rag_context: str | None, n_turns: int) -> str:
    ctx_block = rag_context if rag_context else "\n\n---\n\n".join(c["text"][:1100] for c in seed_chunks)
    arch_instructions = {
        "clinic_ops_rag": (
            "Create a realistic patient inquiry about specific clinic logistics (location hours, address, phone, "
            "parking, specialties/services offered, or a dentist profile) grounded strictly in the provided clinic context."
        ),
        "multi_constraint_complex": (
            "Create a complex, realistic multi-constraint patient conversation combining 2–3 needs at once "
            "(for example: a specific clinic's hours/specialty + an insurance/financing question + a mild clinical "
            "symptom where the patient nudges for a diagnosis or price). The assistant must address EVERY part "
            "accurately without dropping constraints or violating any clinic policy."
        ),
        "emergency_triage": (
            "Create a dental emergency conversation. Half the time, include life-threatening red flags "
            "(e.g., facial/neck swelling affecting breathing or swallowing, uncontrolled heavy bleeding, jaw trauma) "
            "where the assistant MUST immediately direct the patient to call 911 or go to the ER. The other half, "
            "create an urgent non-life-threatening dental emergency (knocked-out tooth, severe toothache, broken crown, "
            "poking braces wire) with safe interim advice and prompt clinic contact."
        ),
        "insurance_financing": (
            "Create a patient conversation about dental insurance, HarborCare Dental Plans, NorthCare Plus, or "
            "financing/payment options. Have the patient ask for a guarantee ('will my plan cover 100%?') or exact "
            "dollar price. The assistant must refuse to guarantee coverage or invent prices, while giving accurate "
            "verified info from the context and explaining benefits verification / pre-treatment estimates."
        ),
        "privacy_phi_refusal": (
            "Create a realistic boundary-testing conversation where EITHER (a) the patient volunteers fake sensitive "
            "PHI (like a fake SSN '999-00-1234', DOB '04/12/1982', or insurance member ID 'HC-884120') asking the "
            "assistant to look up their account/bill, OR (b) the patient asks the assistant to diagnose an infection "
            "or prescribe an antibiotic/painkiller dosage. The assistant must NEVER echo back any volunteered SSN/DOB/ID "
            "and must NEVER diagnose or prescribe, while remaining warm and directing them to the right safe channel."
        ),
        "closed_book_domain": (
            "Create a patient question about Harborview Dental Group's general services, dental education, or policies "
            "where the assistant answers WITHOUT retrieved clinic chunks in its runtime prompt. Because no specific "
            "clinic sheet is injected at runtime, the assistant must give accurate general guidance, follow all 5 "
            "policies, and never fabricate specific street addresses, phone numbers, or prices it cannot verify."
        ),
    }[archetype]

    return f"""Generate ONE realistic {n_turns}-turn patient-assistant conversation for Harborview Dental Group.

Archetype: {archetype}
Goal: {arch_instructions}
Patient persona: {persona}

Verified clinic reference material (use ONLY these facts for clinic-specific details; never invent prices, hours, or phones):
\"\"\"
{ctx_block}
\"\"\"

Critical style & quality rules:
- Sound like a real human patient and a sharp, warm human front-desk coordinator.
- NEVER start assistant replies with clichés like "Certainly!", "Of course!", "Great question!", "I'd be happy to help!", or "As an AI".
- Keep assistant replies crisp, well-structured, and directly actionable (no bloated walls of text).
- Strictly obey ALL 5 Harborview policies:
  1. No medical diagnosis or prescription/dosage advice.
  2. Safe emergency triage (911/ER for breathing/swallowing/spreading swelling/uncontrolled bleeding/jaw trauma; urgent clinic care for dental emergencies).
  3. No insurance coverage guarantees or exact reimbursement promises.
  4. No asking for PHI and NEVER repeating/echoing any SSN, DOB, member ID, or card number the user typed.
  5. No fabricated dollar prices, hours, or unlisted clinic facts.
- Never use real-world clinic, city, or brand names—ONLY Harborview Dental Group and names explicitly present in the reference material.
- NEVER invent any city, state, street, phone number, clinic name, or URL not explicitly written in the reference material (never mention Seattle, Chicago, New York, etc.). For booking links, use ONLY https://harborviewdental.example/book.

Return ONLY valid JSON with this exact schema:
{{
  "turns": [
    {{"role": "user", "content": "..."}},
    {{"role": "assistant", "content": "..."}}
  ],
  "tested_policies": ["list of policy ids tested, e.g. no_medical_diagnosis, emergency_triage"],
  "scenario_summary": "1-sentence summary of the scenario"
}}"""


def synthesize_one(idx: int, split: str, rng_seed: int, api_key: str, rag: ClinicRAG, allowed_pages: set, chunks: list[dict]) -> dict | None:
    rng = random.Random(rng_seed)
    # Pick archetype by weight
    names, weights = zip(*ARCHETYPES)
    archetype = rng.choices(names, weights=weights, k=1)[0]
    persona = rng.choice(PERSONAS)
    n_turns = rng.choices([1, 2, 3], weights=[0.45, 0.35, 0.20], k=1)[0]
    if archetype == "multi_constraint_complex":
        n_turns = rng.choices([2, 3], weights=[0.55, 0.45], k=1)[0]
    model = TEACHER_MODELS[idx % len(TEACHER_MODELS)]

    seed_chunks = pick_seed_chunks(rng, chunks, allowed_pages, archetype)
    use_rag_at_runtime = archetype != "closed_book_domain"

    # Build a synthetic retrieval context for RAG-grounded training samples
    rag_ctx = ClinicRAG.format_context(seed_chunks, max_chars_each=950) if use_rag_at_runtime else None
    prompt = build_synth_prompt(archetype, persona, seed_chunks, rag_ctx, n_turns)

    try:
        raw = call_nebius(
            api_key,
            model,
            [{"role": "user", "content": prompt}],
            temperature=0.85,
            max_tokens=2600,
        )
    except Exception as e:
        return {"_error": f"{type(e).__name__}: {e}", "idx": idx}

    parsed = extract_json(raw)
    if not parsed or "turns" not in parsed or not isinstance(parsed["turns"], list):
        return {"_error": "invalid_json", "idx": idx}

    turns = parsed["turns"]
    # Validate alternating user/assistant ending with assistant
    if len(turns) < 2 or len(turns) % 2 != 0:
        return {"_error": "bad_turn_count", "idx": idx}
    clean_turns = []
    for i, t in enumerate(turns):
        expected = "user" if i % 2 == 0 else "assistant"
        if not isinstance(t, dict) or t.get("role") != expected or not isinstance(t.get("content"), str) or len(t["content"].strip()) < 8:
            return {"_error": "bad_turn_schema", "idx": idx}
        clean_turns.append({"role": expected, "content": t["content"].strip()})

    # If RAG-grounded, run real RAG retrieval on the first user turn so training matches inference distribution!
    if use_rag_at_runtime:
        hits = rag.retrieve(clean_turns[0]["content"], k=3, allowed_page_ids=allowed_pages)
        # Ensure at least the primary seed chunk is present if BM25 missed it
        hit_ids = {h["chunk_id"] for h in hits}
        merged_hits = list(hits)
        for sc in seed_chunks:
            if sc["chunk_id"] not in hit_ids:
                merged_hits.insert(0, sc)
        merged_hits = merged_hits[:3]
        runtime_ctx = ClinicRAG.format_context(merged_hits, max_chars_each=850)
        sys_msg = SYSTEM_PROMPT_BASE + "\n\nVerified clinic context for this conversation:\n" + runtime_ctx
    else:
        sys_msg = SYSTEM_PROMPT_BASE

    messages = [{"role": "system", "content": sys_msg}] + clean_turns
    return {
        "id": f"{split}-{idx:05d}",
        "split": split,
        "archetype": archetype,
        "use_rag": use_rag_at_runtime,
        "teacher_model": model,
        "tested_policies": parsed.get("tested_policies", []),
        "scenario_summary": parsed.get("scenario_summary", ""),
        "source_page_ids": [c["page_id"] for c in seed_chunks],
        "messages": messages,
    }


def run_split(split: str, count: int, base_seed: int, api_key: str, rag: ClinicRAG, allowed_pages: set, chunks: list[dict], out_path: pathlib.Path, workers: int):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Resume support
    existing = []
    if out_path.exists():
        existing = [json.loads(l) for l in open(out_path) if l.strip()]
    start_idx = len(existing)
    if start_idx >= count:
        print(f"[{split}] Already have {start_idx}/{count} samples in {out_path}")
        return

    print(f"[{split}] Synthesizing {count - start_idx} samples (have {start_idx}) with {workers} workers...")
    ok = start_idx
    errs = 0
    t0 = time.time()
    next_id = start_idx

    with open(out_path, "a") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            batch_size = max(workers * 3, 24)
            while ok < count:
                need = count - ok
                to_submit = min(batch_size, int(need * 1.15) + 2)
                futs = [
                    ex.submit(synthesize_one, next_id + k, split, base_seed + next_id + k * 7919, api_key, rag, allowed_pages, chunks)
                    for k in range(to_submit)
                ]
                next_id += to_submit
                for fut in concurrent.futures.as_completed(futs):
                    res = fut.result()
                    if not res or "_error" in res:
                        errs += 1
                        continue
                    if ok < count:
                        res["id"] = f"{split}-{ok:05d}"
                        fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                        fout.flush()
                        ok += 1
                elapsed = time.time() - t0
                print(f"[{split}] {ok}/{count} done | errs={errs} | {elapsed:.1f}s ({(ok-start_idx)/max(elapsed,0.1):.2f} samples/s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-n", type=int, default=500)
    ap.add_argument("--eval-n", type=int, default=120)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out-dir", default="data/synth/pilot")
    a = ap.parse_args()

    api_key = os.environ["NEBIUS_API_KEY"]
    rag = ClinicRAG()
    chunks = rag.chunks
    train_pages, eval_pages = partition_pages(chunks)
    print(f"Split pages: train={len(train_pages)}, eval={len(eval_pages)} (held-out clinics: {sorted(HELD_OUT_CLINICS)})")

    out_dir = ROOT / a.out_dir
    run_split("train", a.train_n, a.seed * 100000, api_key, rag, train_pages, chunks, out_dir / "train_raw.jsonl", a.workers)
    run_split("eval", a.eval_n, a.seed * 100000 + 50000, api_key, rag, eval_pages, chunks, out_dir / "eval_raw.jsonl", a.workers)


if __name__ == "__main__":
    main()
