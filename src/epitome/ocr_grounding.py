from rapidfuzz import fuzz, process
import re

def chunk_text(text, window=500, overlap=100):
    chunks = []
    step = window - overlap
    for start in range(0, len(text), step):
        chunk = text[start:start + window]
        chunks.append((start, chunk))
    return chunks

def ground_in_ocr_fast(query, text, min_score=90):
    # 1. Exact search first
    m = re.search(re.escape(query), text, flags=re.IGNORECASE)
    if m:
        return {
            "matched_text": m.group(),
            "start": m.start(),
            "end": m.end(),
            "score": 100,
            "match_type": "exact",
        }

    # 2. Retrieve likely chunks cheaply
    chunks = chunk_text(text, window=max(500, len(query) * 4), overlap=len(query))

    choices = [chunk for _, chunk in chunks]

    best = process.extractOne(
        query,
        choices,
        scorer=fuzz.partial_ratio,
    )

    if best is None:
        return None

    best_chunk, score, chunk_idx = best

    if score < min_score:
        return None

    chunk_start, chunk = chunks[chunk_idx]

    # 3. Within the best chunk, find the best local substring
    # approximate length around query length
    qlen = len(query)
    candidates = []

    for i in range(0, max(1, len(chunk) - qlen + 1)):
        candidate = chunk[i:i + qlen]
        s = fuzz.ratio(query.lower(), candidate.lower())
        candidates.append((s, i, candidate))

    s, local_start, candidate = max(candidates, key=lambda x: x[0])

    return {
        "matched_text": candidate,
        "start": chunk_start + local_start,
        "end": chunk_start + local_start + len(candidate),
        "score": s,
        "chunk_score": score,
        "match_type": "rapidfuzz",
    }
