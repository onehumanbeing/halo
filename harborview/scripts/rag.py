#!/usr/bin/env python3
"""Deterministic, zero-dependency BM25 + title-boost RAG retriever over anonymized clinic chunks."""
import json
import math
import pathlib
import re
from collections import Counter

DEFAULT_CHUNKS = pathlib.Path(__file__).resolve().parents[1] / "data" / "anon" / "clinic-da" / "chunks.jsonl"
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
    "has", "have", "how", "i", "if", "in", "is", "it", "me", "my", "of", "on", "or", "our",
    "that", "the", "their", "them", "they", "this", "to", "us", "we", "what", "when", "where",
    "which", "who", "will", "with", "you", "your",
}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 1 and t not in STOPWORDS]


class ClinicRAG:
    def __init__(self, chunks_path: pathlib.Path = DEFAULT_CHUNKS, k1: float = 1.5, b: float = 0.75):
        self.chunks = [json.loads(line) for line in open(chunks_path)]
        self.k1 = k1
        self.b = b
        self.N = len(self.chunks)
        self.doc_tf = []
        self.title_toks = []
        self.doc_len = []
        df = Counter()

        for c in self.chunks:
            toks = tokenize(c["text"])
            tf = Counter(toks)
            self.doc_tf.append(tf)
            self.title_toks.append(set(tokenize(c["title"])))
            self.doc_len.append(len(toks))
            for t in tf:
                df[t] += 1

        self.avgdl = sum(self.doc_len) / max(1, self.N)
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def retrieve(self, query: str, k: int = 4, allowed_page_ids: set | None = None) -> list[dict]:
        qtoks = tokenize(query)
        if not qtoks:
            return []
        scores = []
        for idx, tf in enumerate(self.doc_tf):
            if allowed_page_ids is not None and self.chunks[idx]["page_id"] not in allowed_page_ids:
                continue
            dl = self.doc_len[idx]
            s = 0.0
            for t in qtoks:
                f = tf.get(t, 0)
                if f == 0:
                    continue
                idf = self.idf.get(t, 0.0)
                s += idf * (f * (self.k1 + 1)) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
                if t in self.title_toks[idx]:
                    s += idf * 0.6
            # Slight tier boost for core operational pages (locations, insurance, emergency, FAQs)
            tier = self.chunks[idx]["tier"]
            if tier == "core_ops":
                s *= 1.18
            elif tier == "services_clinical":
                s *= 1.06
            if s > 0:
                scores.append((s, idx))
        scores.sort(reverse=True)
        out = []
        seen_pages = set()
        for s, idx in scores:
            c = self.chunks[idx]
            # Avoid returning 3 chunks from the exact same page unless needed
            if c["page_id"] in seen_pages and len(scores) > k * 2:
                continue
            seen_pages.add(c["page_id"])
            out.append({**c, "score": round(s, 3)})
            if len(out) >= k:
                break
        return out

    @staticmethod
    def format_context(hits: list[dict], max_chars_each: int = 900) -> str:
        parts = []
        for i, h in enumerate(hits, 1):
            snippet = h["text"][:max_chars_each].strip()
            parts.append(f"[Source {i}: {h['title']}]\n{snippet}")
        return "\n\n---\n\n".join(parts)


if __name__ == "__main__":
    rag = ClinicRAG()
    for q in [
        "What are the hours and phone number for the Lindenwood clinic?",
        "Do you accept HarborCare Dental Plans or offer dental financing?",
        "My child knocked out a permanent tooth what should I do right now?",
    ]:
        print("QUERY:", q)
        for h in rag.retrieve(q, k=2):
            print(f"  [{h['score']}] ({h['tier']}) {h['title']} -> {h['url']}")
