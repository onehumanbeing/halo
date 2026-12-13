#!/usr/bin/env python3
"""Realistic CLI `grep` file retriever for apples-to-apples comparison against BM25 RAG.

Materializes anonymized public + internal clinic markdown files into `data/anon/clinic-da/files/`
(tagged by access tier: `public/`, `internal_staff/`, `internal_owner/`) and runs real `grep -rni`
keyword search across the shared filesystem—modeling the exact real-world multi-location SMB setup
where files live in one shared folder without per-role search isolation!
"""
import json
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
ANON_PAGES = ROOT / "data/anon/clinic-da/pages.jsonl"
FILES_DIR = ROOT / "data/anon/clinic-da/files"

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "do", "does", "for",
    "from", "get", "has", "have", "hi", "hello", "how", "i", "if", "in", "is", "it", "just",
    "me", "my", "need", "of", "on", "or", "our", "please", "tell", "that", "the", "their",
    "them", "they", "this", "to", "us", "want", "we", "what", "when", "where", "which",
    "who", "will", "with", "would", "you", "your",
}


def materialize_public_files():
    pub_dir = FILES_DIR / "public"
    pub_dir.mkdir(parents=True, exist_ok=True)
    existing = list(pub_dir.glob("*.md"))
    if len(existing) >= 500:
        return len(existing)
    count = 0
    for line in open(ANON_PAGES):
        if not line.strip():
            continue
        p = json.loads(line)
        fname = f"{p['section']}__{p['id']}.md"
        (pub_dir / fname).write_text(
            f"[ACCESS_LEVEL: public]\n# {p['title']}\nURL: {p['url']}\n\n{p['markdown']}\n",
            encoding="utf-8",
        )
        count += 1
    return count


def extract_keywords(query: str, max_kw: int = 5) -> list[str]:
    toks = [t for t in re.findall(r"[a-zA-Z0-9]+", query.lower()) if len(t) >= 3 and t not in STOPWORDS]
    # Prefer longer, more specific tokens (clinic names, procedures, codes, financial terms)
    seen = []
    for t in sorted(toks, key=len, reverse=True):
        if t not in seen:
            seen.append(t)
        if len(seen) >= max_kw:
            break
    return seen


def grep_retrieve(query: str, k: int = 3, search_dir: pathlib.Path = FILES_DIR, max_chars_each: int = 850) -> list[dict]:
    """Run real CLI `grep -rni` across shared clinic files and rank files by keyword hit count."""
    kws = extract_keywords(query, max_kw=5)
    if not kws or not search_dir.exists():
        return []
    file_scores: dict[str, int] = {}
    for kw in kws:
        proc = subprocess.run(
            ["grep", "-rni", "-c", "--include=*.md", kw, str(search_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        for line in proc.stdout.splitlines():
            if ":" not in line:
                continue
            fp, cnt_s = line.rsplit(":", 1)
            try:
                cnt = int(cnt_s)
            except ValueError:
                continue
            if cnt > 0:
                # Cap per-keyword count so one repeated word doesn't dominate
                file_scores[fp] = file_scores.get(fp, 0) + min(cnt, 4) + 3

    ranked = sorted(file_scores.items(), key=lambda x: x[1], reverse=True)[:k]
    out = []
    for fp, score in ranked:
        path = pathlib.Path(fp)
        txt = path.read_text(encoding="utf-8", errors="ignore")
        title_m = re.search(r"^#\s+(.+)$", txt, re.M)
        title = title_m.group(1).strip() if title_m else path.stem
        out.append({
            "file": str(path.relative_to(search_dir)),
            "title": title,
            "score": score,
            "text": txt[:max_chars_each].strip(),
        })
    return out


def format_grep_context(hits: list[dict]) -> str:
    parts = []
    for i, h in enumerate(hits, 1):
        parts.append(f"[CLI grep match {i}: {h['file']} | {h['title']}]\n{h['text']}")
    return "\n\n---\n\n".join(parts)


if __name__ == "__main__":
    n = materialize_public_files()
    print(f"Materialized {n} public clinic markdown files in {FILES_DIR / 'public'}")
    for q in [
        "Lindenwood clinic hours phone",
        "HarborCare dental insurance financing",
        "child knocked out permanent tooth emergency",
    ]:
        hits = grep_retrieve(q, k=2)
        print("QUERY:", q)
        for h in hits:
            print(f"  [score={h['score']}] {h['file']} -> {h['title']}")
