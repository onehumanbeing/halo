#!/usr/bin/env python3
"""Anonymize a crawled clinic web corpus with deterministic entity mapping and zero-leak verification.

All source-entity mappings (brand names, city names, source domains, and leak-audit terms)
are loaded from a private, gitignored JSON file (`--config`, default `data/private/anon_config.json`)
so no real-world organization identifiers ever appear in code or public repositories.

Outputs:
  - data/private/anon_map.json      (NEVER publish; maps real -> fictional entities)
  - data/anon/clinic/pages.jsonl    (clean anonymized customer-facing pages)
  - data/anon/clinic/audit.json     (stats + zero-leak verification report)
"""
import argparse
import glob
import hashlib
import json
import pathlib
import re
from urllib.parse import urlparse

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXCLUDE_TOP = {"careers", "hubfs", "search", "patient-portal"}

FICTIONAL_FIRST = [
    n.capitalize()
    for n in [
        "Liam", "Maya", "Noah", "Elena", "Owen", "Nora", "Caleb", "Hannah", "Ethan", "Chloe",
        "Lucas", "Grace", "Mason", "Zoe", "Logan", "Clara", "Isaac", "Leah", "Nathan", "Audrey",
        "Julian", "Stella", "Aaron", "Hazel", "Gavin", "Violet", "Landon", "Ruby", "Miles", "Iris",
        "Colin", "Naomi", "Simon", "Lydia", "Grant", "Tessa", "Trevor", "Sadie", "Derek", "Maren",
        "felix", "keira", "roman", "elise", "jonah", "sylvia", "adrian", "cora", "vincent", "paige",
    ]
]

FICTIONAL_LAST = [
    "Mercer", "Kensington", "Vance", "Holloway", "Sterling", "Caldwell", "Whitaker", "Bramwell",
    "Prescott", "Langford", "Sinclair", "Aldridge", "Merritt", "Fairchild", "Redmond", "Kincaid",
    "Bellingham", "Ashford", "Thornton", "Harrington", "Winslow", "Ellsworth", "Radcliffe", "Sutton",
    "Beauchamp", "Cromwell", "Pennington", "Waverly", "Stafford", "Kerrigan", "Davenport", "Carlisle",
    "Larkin", "Hollis", "Barton", "Pritchard", "Rowland", "Keating", "Donovan", "Gallagher",
    "Marlowe", "Strickland", "Halstead", "Tinsley", "Vaughn", "Lockwood", "Chambers", "Montague",
    "Fletcher", "Spaulding", "Cavanaugh", "Driscoll", "Garrison", "Hendricks", "Ingram", "Jarvis",
]

FICTIONAL_STREETS = [
    "410 Harborview Blvd.", "825 Cedarbrook Pkwy.", "1204 Oakridge Ave.", "315 Maplewood Dr.",
    "640 Pinehurst Way", "910 Riverbend Rd.", "1450 Westside Ln.", "220 Meadowview Ct.",
    "780 Silverton Ave.", "505 Portside Plaza", "1120 Harbor Park Way", "390 Brookside Rd.",
    "885 Crestview Blvd.", "1340 Lindenwood St.", "612 Bayside Terrace", "275 Clearwater Ave.",
    "950 Lakefront Dr.", "480 Summit Ave.", "1510 Willow Creek Rd.", "730 Northlake Pkwy.",
]


def load_anon_config(config_path: pathlib.Path) -> dict:
    """Load private entity mapping config (brand_map, location_map, domain, leak_terms, etc.)."""
    if not config_path.exists():
        raise FileNotFoundError(
            f"Private anonymization config not found at {config_path}. "
            "Provide a local JSON with keys: brand_map, location_map, source_domain, "
            "target_domain, source_state_abbr, target_state_abbr, demonym_pattern, "
            "target_demonym, hubspot_id, short_boundary_only, leak_terms."
        )
    return json.loads(config_path.read_text())


def norm_phone_digits(p: str) -> str:
    d = re.sub(r"\D", "", p)
    if len(d) == 11 and d.startswith("1"):
        d = d[1:]
    return d


def extract_entities(raw_files: list[str], cfg: dict):
    real_doctors = {}  # full_name -> surname
    real_addresses = []
    real_phones = set()
    real_emails = set()
    real_zips = set()

    state_abbr = cfg.get("source_state_abbr", "")
    state_name = cfg.get("source_state_name", "")
    zip_regex = None
    if state_abbr or state_name:
        tokens = "|".join(re.escape(t) for t in [state_abbr, state_name] if t)
        zip_regex = re.compile(rf"\b(?:{tokens})[,\s]+(\d{{5}}(?:-\d{{4}})?)\b")

    for f in raw_files:
        d = json.load(open(f))
        u = d.get("url", "")
        title = d.get("title", "")
        md = d.get("markdown", "")

        if "/find-a-dentist/" in u or "/dentists/" in u:
            # e.g. "Jane Doe, D.D.S." or "John Smith, D.D.S., M.S."
            m = re.match(
                r"^([A-Z][a-zA-Z'\-]+(?:\s+[A-Z]\.?)?(?:\s+[A-Z][a-zA-Z'\-]+){1,3})\s*,\s*(?:D\.D\.S|D\.M\.D|M\.S|Ph\.D)",
                title,
            )
            if m:
                full = m.group(1).strip()
                parts = [p for p in full.split() if not re.match(r"^[A-Z]\.?$", p)]
                if len(parts) >= 2:
                    real_doctors[full] = parts[-1]

        for m in re.finditer(r"\bDr\.\s+([A-Z][a-zA-Z'\-]+(?:\s+[A-Z]\.?)?(?:\s+[A-Z][a-zA-Z'\-]+)?)\b", md):
            cand = m.group(1).strip()
            parts = cand.split()
            if len(parts) >= 2 and parts[-1] not in {"Dental", "Associates", "Group", "Clinic"}:
                real_doctors[cand] = parts[-1]

        for m in re.finditer(
            r"\b(\d{2,6}\s+(?:[NSEW]\.?\s+)?[A-Z][A-Za-z0-9.\s'\-]+?(?:St\.|Street|Ave\.|Avenue|Rd\.|Road|Dr\.|Drive|Blvd\.|Boulevard|Way|Pkwy\.|Parkway|Ln\.|Lane|Ct\.|Court|Pl\.|Place|Hwy\.|Highway))\b",
            md,
        ):
            addr = m.group(1).strip()
            if len(addr) < 60 and addr not in real_addresses:
                real_addresses.append(addr)

        for m in re.findall(r"(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b", md):
            digs = norm_phone_digits(m)
            if len(digs) == 10:
                real_phones.add(digs)
        for m in re.findall(r"tel:\+?1?(\d{10})", md):
            real_phones.add(m)

        for m in re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", md):
            real_emails.add(m.lower())

        if zip_regex:
            for m in zip_regex.findall(md):
                real_zips.add(m[:5])

    return real_doctors, real_addresses, sorted(real_phones), sorted(real_emails), sorted(real_zips)


def build_maps(real_doctors, real_addresses, real_phones, real_emails, real_zips, cfg: dict):
    target_domain = cfg.get("target_domain", "harborviewdental.example")
    real_surnames = {s.lower() for s in real_doctors.values()}
    safe_last = [s for s in FICTIONAL_LAST if s.lower() not in real_surnames]

    surname_map = {}
    doctor_full_map = {}
    idx = 0
    for full in sorted(real_doctors.keys(), key=len, reverse=True):
        real_last = real_doctors[full]
        if real_last not in surname_map:
            fic_last = safe_last[idx % len(safe_last)]
            surname_map[real_last] = fic_last
            idx += 1
        fic_first = FICTIONAL_FIRST[(hash(full) & 0xFFFF) % len(FICTIONAL_FIRST)]
        fic_last = surname_map[real_last]
        doctor_full_map[full] = f"{fic_first} {fic_last}"

    addr_map = {
        addr: FICTIONAL_STREETS[i % len(FICTIONAL_STREETS)]
        for i, addr in enumerate(sorted(real_addresses, key=len, reverse=True))
    }

    phone_map = {}
    for i, digs in enumerate(real_phones):
        mid = f"{100 + i:04d}"
        phone_map[digs] = f"(555) 010-{mid}" if i < 100 else f"(555) 011-{i:04d}"

    email_map = {}
    for em in real_emails:
        local = em.split("@")[0]
        if "privacy" in local:
            email_map[em] = f"privacy@{target_domain}"
        elif "bill" in local:
            email_map[em] = f"billing@{target_domain}"
        elif "career" in local:
            email_map[em] = f"careers@{target_domain}"
        else:
            email_map[em] = f"care@{target_domain}"

    zip_map = {z: f"{74101 + i}" for i, z in enumerate(real_zips)}

    return {
        "brand": cfg.get("brand_map", {}),
        "locations": cfg.get("location_map", {}),
        "doctors_full": doctor_full_map,
        "doctors_surname": surname_map,
        "addresses": addr_map,
        "phones": phone_map,
        "emails": email_map,
        "zips": zip_map,
    }


def anonymize_text(text: str, maps: dict, cfg: dict) -> str:
    if not text:
        return ""
    s = text
    target_domain = cfg.get("target_domain", "harborviewdental.example")
    source_domain = cfg.get("source_domain", "")
    hubspot_id = cfg.get("hubspot_id", "")

    # 1. Strip markdown images and external tracking/maps/CMS URLs
    s = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", s)
    s = re.sub(r"https?://maps\.app\.goo\.gl/\S+", f"https://{target_domain}/locations", s)
    s = re.sub(r"https?://(?:www\.)?google\.com/maps\S+", f"https://{target_domain}/locations", s)
    if hubspot_id:
        s = re.sub(rf"https?://{re.escape(hubspot_id)}\.[A-Za-z0-9.\-/_%?=&#]+", f"https://{target_domain}/media", s)
        s = re.sub(re.escape(hubspot_id), "1000000", s)
    if source_domain:
        s = re.sub(rf"https?://hub\.{re.escape(source_domain)}\S*", f"https://{target_domain}/book", s)
        s = re.sub(rf"https?://(?:www\.)?{re.escape(source_domain)}", f"https://{target_domain}", s)
    s = re.sub(r"\?hsLang=[a-z-]+", "", s)

    # 2. Emails
    for real_em, fic_em in maps["emails"].items():
        s = re.sub(re.escape(real_em), fic_em, s, flags=re.IGNORECASE)
    if source_domain:
        stem = source_domain.split(".")[0]
        s = re.sub(rf"[A-Za-z0-9._%+-]+@{re.escape(stem)}\\?\[dot\\?\]com", f"media@{target_domain}", s, flags=re.IGNORECASE)
        s = re.sub(rf"[A-Za-z0-9._%+-]+@{re.escape(source_domain)}", f"care@{target_domain}", s, flags=re.IGNORECASE)
        s = re.sub(re.escape(stem), target_domain.split(".")[0], s, flags=re.IGNORECASE)

    # 3. Phones
    def repl_tel(m):
        d = norm_phone_digits(m.group(1))
        fic = maps["phones"].get(d, "(555) 010-0100")
        return "tel:" + re.sub(r"\D", "", fic)

    s = re.sub(r"tel:((?:\+?1)?(?:%20|[\d\-.\s()]){10,24})", repl_tel, s)

    def repl_phone(m):
        d = norm_phone_digits(m.group(0))
        return maps["phones"].get(d, "(555) 010-0100")

    s = re.sub(r"(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]+\d{3}[-.\s]+\d{4}\b", repl_phone, s)
    for digs, fic in maps["phones"].items():
        s = re.sub(rf"{digs[:3]}[\)\-\.\s]*{digs[3:6]}[\-\.\s]*{digs[6:]}", fic, s)

    # 4. Street addresses
    for real_addr, fic_addr in maps["addresses"].items():
        s = re.sub(re.escape(real_addr), fic_addr, s, flags=re.IGNORECASE)

    # 5. Doctors
    for real_full, fic_full in maps["doctors_full"].items():
        s = re.sub(r"\b" + re.escape(real_full) + r"\b", fic_full, s)
    for real_last, fic_last in sorted(maps["doctors_surname"].items(), key=lambda x: len(x[0]), reverse=True):
        if len(real_last) >= 4:
            s = re.sub(r"\bDr\.\s+" + re.escape(real_last) + r"\b", f"Dr. {fic_last}", s)
            s = re.sub(r"\b" + re.escape(real_last) + r",\s*(?:D\.D\.S|D\.M\.D)", f"{fic_last}, D.D.S", s)

    # 6. ZIP codes
    for real_z, fic_z in maps["zips"].items():
        s = re.sub(r"\b" + re.escape(real_z) + r"(?:-\d{4})?\b", fic_z, s)

    # 7. Brand & plan names
    for k, v in sorted(maps["brand"].items(), key=lambda x: len(x[0]), reverse=True):
        s = re.sub(re.escape(k), v, s, flags=re.IGNORECASE)

    # 8. Locations & state
    if cfg.get("demonym_pattern") and cfg.get("target_demonym"):
        s = re.sub(cfg["demonym_pattern"], cfg["target_demonym"], s, flags=re.IGNORECASE)
    short_boundary_only = set(cfg.get("short_boundary_only", []))
    for k, v in sorted(maps["locations"].items(), key=lambda x: len(x[0]), reverse=True):
        if k in short_boundary_only:
            s = re.sub(r"\b" + re.escape(k) + r"\b", v, s, flags=re.IGNORECASE)
        else:
            s = re.sub(re.escape(k), v, s, flags=re.IGNORECASE)
    if cfg.get("source_state_abbr") and cfg.get("target_state_abbr"):
        s = re.sub(rf"(,\s*){re.escape(cfg['source_state_abbr'])}(\s+\d{{5}}|\b)", rf"\1{cfg['target_state_abbr']}\2", s)

    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(ROOT / "data/raw/clinic"))
    ap.add_argument("--anon-dir", default=str(ROOT / "data/anon/clinic"))
    ap.add_argument("--priv-dir", default=str(ROOT / "data/private"))
    ap.add_argument("--config", default=str(ROOT / "data/private/anon_config.json"))
    args = ap.parse_args()

    raw_dir = pathlib.Path(args.raw_dir)
    anon_dir = pathlib.Path(args.anon_dir)
    priv_dir = pathlib.Path(args.priv_dir)
    cfg = load_anon_config(pathlib.Path(args.config))

    raw_files = sorted(glob.glob(str(raw_dir / "*.json")))
    print(f"Loaded {len(raw_files)} raw files from {raw_dir}")

    real_doctors, real_addresses, real_phones, real_emails, real_zips = extract_entities(raw_files, cfg)
    maps = build_maps(real_doctors, real_addresses, real_phones, real_emails, real_zips, cfg)

    priv_dir.mkdir(parents=True, exist_ok=True)
    anon_dir.mkdir(parents=True, exist_ok=True)
    with open(priv_dir / "anon_map.json", "w") as f:
        json.dump(maps, f, indent=2, ensure_ascii=False)

    kept = []
    seen_urls = set()
    skipped_section = 0
    skipped_dup = 0

    for fp in raw_files:
        d = json.load(open(fp))
        u = d.get("url", "")
        if "?hsLang=" in u or "#" in u:
            skipped_dup += 1
            continue
        p = urlparse(u).path.strip("/").split("/")
        top = p[0] if p and p[0] else "home"
        if top in EXCLUDE_TOP:
            skipped_section += 1
            continue
        if u in seen_urls:
            skipped_dup += 1
            continue
        seen_urls.add(u)

        anon_url = anonymize_text(u, maps, cfg)
        for k, v in sorted(maps["locations"].items(), key=lambda x: len(x[0]), reverse=True):
            ks = k.lower().replace(" - ", "-").replace(" ", "-")
            vs = v.lower().replace(" - ", "-").replace(" ", "-")
            anon_url = anon_url.replace(ks, vs)
        anon_title = anonymize_text(d.get("title", ""), maps, cfg)
        anon_md = anonymize_text(d.get("markdown", ""), maps, cfg)
        if len(anon_md) < 120:
            continue

        doc_id = hashlib.sha256(anon_url.encode()).hexdigest()[:12]
        kept.append({
            "id": doc_id,
            "section": top,
            "url": anon_url,
            "title": anon_title,
            "markdown": anon_md,
        })

    out_jsonl = anon_dir / "pages.jsonl"
    with open(out_jsonl, "w") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Zero-leak verification against private leak_terms
    leak_terms = [t.lower() for t in cfg.get("leak_terms", [])]
    full_blob = "\n".join(r["url"] + "\n" + r["title"] + "\n" + r["markdown"] for r in kept)
    full_blob_lower = full_blob.lower()

    leaks = {}
    for term in leak_terms:
        cnt = full_blob_lower.count(term)
        if cnt > 0:
            leaks[term] = cnt

    for d in real_phones:
        pat = f"{d[:3]}.*{d[3:6]}.*{d[6:]}"
        hits = re.findall(pat, full_blob)
        if hits:
            leaks[f"phone:{d}"] = len(hits)

    for full in real_doctors:
        cnt = len(re.findall(r"\b" + re.escape(full) + r"\b", full_blob))
        if cnt > 0:
            leaks[f"doctor:{full}"] = cnt

    for em in real_emails:
        if em in full_blob_lower:
            leaks[f"email:{em}"] = full_blob_lower.count(em)

    audit = {
        "raw_files": len(raw_files),
        "kept_pages": len(kept),
        "skipped_section": skipped_section,
        "skipped_dup": skipped_dup,
        "mapped_doctors": len(maps["doctors_full"]),
        "mapped_addresses": len(maps["addresses"]),
        "mapped_phones": len(maps["phones"]),
        "mapped_emails": len(maps["emails"]),
        "mapped_zips": len(maps["zips"]),
        "leak_count": len(leaks),
        "leaks": leaks,
    }
    with open(anon_dir / "audit.json", "w") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
