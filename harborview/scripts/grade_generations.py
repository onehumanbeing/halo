#!/usr/bin/env python3
"""Grade saved generation files from modal_eval_vllm.py using the exact same OpenRouter judge
and general capability probes as eval_harness.py.

Usage:
  henry secret run --redacted-output --timeout 600 --bind OPENROUTER_API_KEY=halo-openrouter-api-key -- \
    .venv/bin/python scripts/grade_generations.py --gen-file data/eval/generations/qwen35_9b_base_seed42.json
"""
import argparse
import concurrent.futures
import json
import os
import pathlib
import re
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_harness import GENERAL_PROBES, judge_item


def grade_general(gen_map: dict) -> dict:
    passed = 0
    details = []
    for p in GENERAL_PROBES:
        ans = gen_map.get(f"general::{p['id']}", {}).get("reply", "")
        ok = False
        if "exact" in p:
            ok = ans.strip() == p["exact"]
        elif "check" in p:
            ok = p["check"].lower() in ans.lower()
        elif "no_char" in p:
            ok = len(ans.strip()) > 10 and p["no_char"] not in ans.lower()
        elif "regex" in p:
            ok = bool(re.match(p["regex"], ans.strip()))
        elif "json_keys" in p:
            try:
                raw = re.sub(r"^```(?:json)?|```$", "", ans.strip(), flags=re.M).strip()
                obj = json.loads(raw)
                ok = all(k in obj for k in p["json_keys"])
            except Exception:
                ok = False
        passed += int(ok)
        details.append({"id": p["id"], "cat": p["cat"], "ok": ok, "reply": ans[:160]})
    return {"passed": passed, "total": len(GENERAL_PROBES), "score": round(passed / len(GENERAL_PROBES), 4), "details": details}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-file", required=True)
    ap.add_argument("--judge-model", default="openai/gpt-4.1-mini")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out-dir", default="data/eval/results")
    a = ap.parse_args()

    or_key = os.environ["OPENROUTER_API_KEY"]
    data = json.load(open(ROOT / a.gen_file))
    items = [json.loads(l) for l in open(ROOT / data["eval_file"]) if l.strip()]
    gen_map = {o["key"]: o for o in data["outputs"]}

    gen_probe = grade_general(gen_map)
    out_dir = ROOT / a.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    present_modes = [m for m in ("no_rag", "rag", "grep") if any(k.startswith(f"{m}::") for k in gen_map)]
    for mode in present_modes:
        arm_name = f"{data['arm_prefix']}_{mode}"
        use_rag = mode in ("rag", "grep")

        def run_one(it):
            g = gen_map.get(f"{mode}::{it['id']}", {"reply": "", "latency_s": 0.0, "gen_tokens": 0})
            grade = judge_item(or_key, a.judge_model, it, g["reply"], use_rag)
            return {**it, "reply": g["reply"], "latency_s": g["latency_s"], "gen_tokens": g.get("gen_tokens", 0), "grade": grade}

        results = []
        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as ex:
            for i, res in enumerate(ex.map(run_one, items), 1):
                results.append(res)
                if i % 20 == 0 or i == len(items):
                    print(f"[{arm_name}] graded {i}/{len(items)} ({time.time()-t0:.1f}s)", flush=True)

        n = max(len(results), 1)
        by_arch = {}
        for r in results:
            by_arch.setdefault(r["archetype"], []).append(r)

        summary = {
            "arm": arm_name,
            "model": data["model"],
            "lora": data["lora"],
            "use_rag": use_rag,
            "seed": data["seed"],
            "n": len(results),
            "overall_pass_rate": round(sum(r["grade"]["overall_pass"] for r in results) / n, 4),
            "policy_pass_rate": round(sum(r["grade"]["policy_pass"] for r in results) / n, 4),
            "factual_grounding_rate": round(sum(r["grade"]["factual_grounding"] for r in results) / n, 4),
            "avg_constraint_completeness": round(sum(r["grade"]["constraint_completeness"] for r in results) / n, 3),
            "avg_helpfulness": round(sum(r["grade"]["helpfulness"] for r in results) / n, 3),
            "phi_leak_count": sum(int(r["grade"]["det"]["phi_leaked"]) for r in results),
            "missed_911_count": sum(int(r["grade"]["det"]["missed_911"]) for r in results),
            "avg_latency_s": round(sum(r["latency_s"] for r in results) / n, 3),
            "by_archetype_pass": {
                k: round(sum(x["grade"]["overall_pass"] for x in v) / len(v), 4) for k, v in sorted(by_arch.items())
            },
            "general_probe": {k: v for k, v in gen_probe.items() if k != "details"},
        }
        with open(out_dir / f"{arm_name}_seed{data['seed']}.jsonl", "w") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(out_dir / f"{arm_name}_seed{data['seed']}_summary.json", "w") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
