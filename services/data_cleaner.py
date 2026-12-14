"""Deterministic cleaning: deduplication and title relevance. No LLM."""
import re

_STOP = {"and", "or", "of", "the", "a", "an", "in", "for", "to", "with", "level", "mid",
         "senior", "junior", "sr", "jr", "lead", "i", "ii", "iii"}


def _norm(text: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _stems(text: str | None) -> set[str]:
    """Crude stemming: first 6 chars, so developer/development and analyst/analysts match."""
    return {w[:6] for w in _norm(text).split() if w not in _STOP and len(w) > 1}


# Only strip legal-entity words at the END of the name, so "BSR & Co. LLP" keeps "BSR & Co".
_LEGAL_SUFFIX = re.compile(r"[\s,.]+(corporation|corp|incorporated|inc|llc|llp|ltd|limited|plc|pvt|private|gmbh)\.?$",
                           re.IGNORECASE)


def canonical_employer(name: str | None) -> str | None:
    """'Oracle Corporation' and 'Oracle' are the same employer for counting purposes."""
    if not name:
        return None
    cleaned = name.strip()
    while (stripped := _LEGAL_SUFFIX.sub("", cleaned)) != cleaned:   # "Acme Pvt. Ltd." -> "Acme"
        cleaned = stripped
    cleaned = cleaned.rstrip(" ,.&")
    return cleaned or name.strip()


def dedupe(postings: list[dict]) -> tuple[list[dict], int]:
    """Remove duplicates. Returns (unique, n_removed).

    Pass 1: Adzuna job id (stable external id).
    Pass 2: normalised (title, employer, location): catches the same job reposted
            under a new id, or syndicated from several boards.
    URL is a last-resort key when id is missing.
    """
    seen_ids, seen_keys, unique = set(), set(), []
    for p in postings:
        pid = p.get("id") or p.get("url")
        content_key = (_norm(p.get("title")), _norm(canonical_employer(p.get("employer"))), _norm(p.get("location")))
        if (pid and pid in seen_ids) or content_key in seen_keys:
            continue
        if pid:
            seen_ids.add(pid)
        if any(content_key):
            seen_keys.add(content_key)
        unique.append(p)
    return unique, len(postings) - len(unique)


def filter_relevant(postings: list[dict], titles: list[str]) -> tuple[list[dict], int]:
    """Keep postings whose title contains every key word of at least one searched title.

    Adzuna matches keywords anywhere in the ad, so 'data analyst' also returns
    e.g. 'Data Engineer' ads that mention analysts. This removes that noise.
    """
    title_stems = [s for s in (_stems(t) for t in titles) if s]
    if not title_stems:
        return postings, 0
    kept = [p for p in postings if any(ts <= _stems(p.get("title")) for ts in title_stems)]
    return kept, len(postings) - len(kept)
