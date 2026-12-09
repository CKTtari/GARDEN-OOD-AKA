import argparse
import csv
import json
import math
import random
import re
import sqlite3
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

from garden_adaptive_core import select_operating_threshold


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "fever_hf" / "raw"
TRAIN_PATH = RAW_DIR / "train.jsonl"
DEV_PATH = RAW_DIR / "shared_task_dev.jsonl"
WIKI_ZIP = RAW_DIR / "wiki-pages.zip"
PROCESSED_DIR = ROOT / "data" / "processed" / "fever_external_acquisition"
OUT_DIR = ROOT / "results"
TEX_DATA = ROOT / "results"

TITLE_DB = PROCESSED_DIR / "fever_wiki_title_index.sqlite"

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "been",
    "by",
    "for",
    "from",
    "has",
    "have",
    "in",
    "into",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "there",
    "this",
    "to",
    "was",
    "were",
    "which",
    "with",
}

FEVER_ESCAPES = {
    "-LRB-": " ",
    "-RRB-": " ",
    "-LSB-": " ",
    "-RSB-": " ",
    "-LCB-": " ",
    "-RCB-": " ",
    "-COLON-": " ",
}


def normalize_text(text):
    text = str(text or "")
    for src, dst in FEVER_ESCAPES.items():
        text = text.replace(src, dst)
    text = text.replace("_", " ")
    return " ".join(text.replace("\r", " ").replace("\n", " ").split())


def tokenize(text, keep_stop=False):
    toks = TOKEN_RE.findall(normalize_text(text).lower())
    if keep_stop:
        return [t for t in toks if len(t) > 1]
    return [t for t in toks if len(t) > 1 and t not in STOPWORDS]


def title_text(page_id):
    return normalize_text(page_id)


def wiki_members():
    if not WIKI_ZIP.exists():
        raise FileNotFoundError(f"Missing FEVER wiki zip: {WIKI_ZIP}")
    with zipfile.ZipFile(WIKI_ZIP) as zf:
        return sorted(
            name
            for name in zf.namelist()
            if name.startswith("wiki-pages/wiki-") and name.endswith(".jsonl")
        )


def raw_requirements():
    missing = [p for p in [TRAIN_PATH, DEV_PATH, WIKI_ZIP] if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing FEVER raw files. Run src/tmp/download_fever_raw.py first. Missing: "
            + ", ".join(str(p) for p in missing)
        )


def gold_groups(row):
    groups = []
    for group in row.get("evidence") or []:
        pairs = []
        for ev in group:
            if len(ev) < 4:
                continue
            page = ev[2]
            sent = ev[3]
            if page and sent is not None and int(sent) >= 0:
                pairs.append((str(page), int(sent)))
        if pairs:
            groups.append(sorted(set(pairs)))
    return groups


def load_claims(path, limit=None):
    claims = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            groups = gold_groups(row)
            if row.get("label") == "NOT ENOUGH INFO" or not groups:
                continue
            claims.append(
                {
                    "id": int(row["id"]),
                    "claim": normalize_text(row["claim"]),
                    "label": row["label"],
                    "gold_groups": groups,
                    "gold_pages": sorted({page for group in groups for page, _ in group}),
                }
            )
            if limit is not None and len(claims) >= limit:
                break
    if not claims:
        raise ValueError(f"No evidence-bearing FEVER claims loaded from {path}")
    return claims


def select_memory_pages(train_claims, budget):
    counts = Counter()
    for claim in train_claims:
        for page in claim["gold_pages"]:
            counts[page] += 1
    if budget <= 0:
        raise ValueError("--memory-page-budget must be positive.")
    pages = {page for page, _ in counts.most_common(budget)}
    if not pages:
        raise ValueError("Current memory page selection is empty.")
    return pages, counts


def claim_label_type(claim, memory_pages):
    for group in claim["gold_groups"]:
        if all(page in memory_pages for page, _ in group):
            return "id"
    return "external_ood"


def build_title_index(rebuild=False, batch_size=50000):
    raw_requirements()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    if TITLE_DB.exists() and not rebuild:
        with sqlite3.connect(TITLE_DB) as conn:
            row = conn.execute("SELECT value FROM metadata WHERE key='complete'").fetchone()
            if row and row[0] == "1":
                print(f"Reusing title index: {TITLE_DB}", flush=True)
                return
        raise ValueError(f"Found incomplete FEVER title index: {TITLE_DB}. Rerun with --rebuild-title-index.")
    if TITLE_DB.exists():
        TITLE_DB.unlink()
    tmp_db = TITLE_DB.with_suffix(".sqlite.tmp")
    if tmp_db.exists():
        tmp_db.unlink()

    print("[index] Building full FEVER Wikipedia title index", flush=True)
    start = time.time()
    conn = sqlite3.connect(tmp_db)
    try:
        conn.execute("PRAGMA journal_mode=OFF")
        conn.execute("PRAGMA synchronous=OFF")
        conn.execute("PRAGMA temp_store=MEMORY")
        conn.execute("CREATE TABLE page_titles(page_id TEXT PRIMARY KEY, title_text TEXT NOT NULL, title_len INTEGER NOT NULL)")
        conn.execute("CREATE TABLE title_terms(term TEXT NOT NULL, page_id TEXT NOT NULL)")
        conn.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL)")

        page_rows = []
        term_rows = []
        page_count = 0
        with zipfile.ZipFile(WIKI_ZIP) as zf:
            for member in wiki_members():
                with zf.open(member) as raw:
                    for line in raw:
                        data = json.loads(line)
                        page_id = data.get("id") or ""
                        if not page_id:
                            continue
                        tt = title_text(page_id)
                        toks = sorted(set(tokenize(tt)))
                        if not toks:
                            continue
                        page_rows.append((page_id, tt, len(toks)))
                        term_rows.extend((tok, page_id) for tok in toks)
                        page_count += 1
                        if len(page_rows) >= batch_size:
                            conn.executemany("INSERT INTO page_titles VALUES (?, ?, ?)", page_rows)
                            conn.executemany("INSERT INTO title_terms VALUES (?, ?)", term_rows)
                            conn.commit()
                            page_rows.clear()
                            term_rows.clear()
                        if page_count % 250000 == 0:
                            elapsed = max(time.time() - start, 1e-6)
                            print(f"  indexed pages={page_count} rate={page_count / elapsed:.1f}/s", flush=True)
        if page_rows:
            conn.executemany("INSERT INTO page_titles VALUES (?, ?, ?)", page_rows)
            conn.executemany("INSERT INTO title_terms VALUES (?, ?)", term_rows)
            conn.commit()
        print("[index] Creating SQLite indexes and term statistics", flush=True)
        conn.execute("CREATE INDEX idx_title_terms_term ON title_terms(term)")
        conn.execute("CREATE INDEX idx_title_terms_page ON title_terms(page_id)")
        conn.execute(
            "CREATE TABLE title_postings AS "
            "SELECT t.term AS term, t.page_id AS page_id, p.title_len AS title_len "
            "FROM title_terms t JOIN page_titles p ON p.page_id=t.page_id"
        )
        conn.execute("CREATE INDEX idx_title_postings_term ON title_postings(term)")
        conn.execute("CREATE TABLE term_stats AS SELECT term, COUNT(*) AS df FROM title_terms GROUP BY term")
        conn.execute("CREATE UNIQUE INDEX idx_term_stats_term ON term_stats(term)")
        avg_title_len = conn.execute("SELECT AVG(title_len) FROM page_titles").fetchone()[0]
        conn.execute("INSERT INTO metadata VALUES ('complete', '1')")
        conn.execute("INSERT INTO metadata VALUES ('page_count', ?)", (str(page_count),))
        conn.execute("INSERT INTO metadata VALUES ('avg_title_len', ?)", (str(float(avg_title_len)),))
        conn.execute("INSERT INTO metadata VALUES ('source_zip', ?)", (str(WIKI_ZIP.relative_to(ROOT)),))
        conn.commit()
    finally:
        conn.close()
    tmp_db.replace(TITLE_DB)
    print(f"[index] Done pages={page_count} runtime_sec={time.time() - start:.1f}", flush=True)


def connect_title_index():
    if not TITLE_DB.exists():
        raise FileNotFoundError(f"Missing FEVER title index: {TITLE_DB}")
    conn = sqlite3.connect(TITLE_DB)
    ensure_title_postings(conn)
    page_count = int(conn.execute("SELECT value FROM metadata WHERE key='page_count'").fetchone()[0])
    avg_title_len = float(conn.execute("SELECT value FROM metadata WHERE key='avg_title_len'").fetchone()[0])
    return conn, page_count, avg_title_len


def ensure_title_postings(conn):
    row = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='title_postings'").fetchone()
    if row:
        return
    print("[index] Adding materialized title postings for faster FEVER candidate retrieval", flush=True)
    start = time.time()
    conn.execute(
        "CREATE TABLE title_postings AS "
        "SELECT t.term AS term, t.page_id AS page_id, p.title_len AS title_len "
        "FROM title_terms t JOIN page_titles p ON p.page_id=t.page_id"
    )
    conn.execute("CREATE INDEX idx_title_postings_term ON title_postings(term)")
    conn.commit()
    print(f"[index] title_postings ready runtime_sec={time.time() - start:.1f}", flush=True)


def idf(page_count, df):
    return math.log((page_count + 1.0) / (float(df) + 0.5))


def fetch_title(conn, page_id):
    row = conn.execute("SELECT title_text, title_len FROM page_titles WHERE page_id=?", (page_id,)).fetchone()
    if row is None:
        return "", 1
    return row[0], int(row[1])


def retrieve_pages(conn, page_count, avg_title_len, claim_text, top_n, max_df, memory_pages=None):
    q_terms = sorted(set(tokenize(claim_text)))
    if not q_terms:
        return []
    memory_pages = memory_pages if memory_pages is None else set(memory_pages)
    scores = defaultdict(float)
    matched_terms = defaultdict(int)
    for term in q_terms:
        stat = conn.execute("SELECT df FROM term_stats WHERE term=?", (term,)).fetchone()
        if stat is None:
            continue
        df = int(stat[0])
        if df > max_df:
            continue
        term_idf = idf(page_count, df)
        for page_id, title_len in conn.execute(
            "SELECT page_id, title_len FROM title_postings WHERE term=?",
            (term,),
        ):
            if memory_pages is not None and page_id not in memory_pages:
                continue
            denom = 1.0 + 1.2 * (0.25 + 0.75 * float(title_len) / max(avg_title_len, 1e-6))
            scores[page_id] += term_idf * 2.2 / denom
            matched_terms[page_id] += 1
    if not scores:
        return []
    preliminary_k = min(len(scores), max(top_n * 20, top_n))
    preliminary = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:preliminary_k]
    claim_lower = " " + normalize_text(claim_text).lower() + " "
    reranked = []
    q_term_set = set(q_terms)
    for page_id, score in preliminary:
        tt, title_len = fetch_title(conn, page_id)
        title_lower = " " + tt.lower() + " "
        title_tokens = set(tokenize(tt))
        cover = matched_terms[page_id] / max(float(len(title_tokens)), 1.0)
        bonus = 0.0
        if title_lower.strip() and title_lower in claim_lower:
            bonus += 3.0
        if title_tokens and title_tokens.issubset(q_term_set):
            bonus += 1.0
        bonus += 0.4 * cover
        reranked.append((page_id, float(score + bonus)))
    reranked.sort(key=lambda x: (-x[1], x[0]))
    return reranked[:top_n]


def candidate_cache_paths(args):
    limit_tag = "full" if args.limit_dev_claims is None else f"limit{args.limit_dev_claims}"
    stem = (
        f"fever_candidates_mem{args.memory_page_budget}_"
        f"{limit_tag}_page{args.page_budget}_maxdf{args.max_title_df}"
    )
    return PROCESSED_DIR / f"{stem}.jsonl", PROCESSED_DIR / f"{stem}_pages.jsonl"


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def build_candidates(args, claims, memory_pages):
    cand_path, page_path = candidate_cache_paths(args)
    if cand_path.exists() and page_path.exists() and not args.rebuild_candidates:
        print(f"[candidates] Reusing candidate cache: {cand_path.name}", flush=True)
        rows = list(read_jsonl(cand_path))
        return rows, page_path

    conn, page_count, avg_title_len = connect_title_index()
    try:
        rows = []
        selected_pages = set()
        label_counts = Counter()
        start = time.time()
        for idx, claim in enumerate(claims, 1):
            label_type = claim_label_type(claim, memory_pages)
            label_counts[label_type] += 1
            external = retrieve_pages(
                conn,
                page_count,
                avg_title_len,
                claim["claim"],
                args.page_budget,
                args.max_title_df,
                memory_pages=None,
            )
            memory = retrieve_pages(
                conn,
                page_count,
                avg_title_len,
                claim["claim"],
                args.page_budget,
                args.max_title_df,
                memory_pages=memory_pages,
            )
            selected_pages.update(page_id for page_id, _ in external)
            selected_pages.update(page_id for page_id, _ in memory)
            rows.append(
                {
                    "claim_index": idx - 1,
                    "id": claim["id"],
                    "claim": claim["claim"],
                    "fever_label": claim["label"],
                    "label_type": label_type,
                    "ood_label": 0 if label_type == "id" else 1,
                    "gold_groups": claim["gold_groups"],
                    "gold_pages": claim["gold_pages"],
                    "external_pages": external,
                    "memory_pages": memory,
                }
            )
            if idx % 1000 == 0:
                elapsed = max(time.time() - start, 1e-6)
                print(
                    f"  retrieved candidates for {idx}/{len(claims)} claims "
                    f"rate={idx / elapsed:.1f}/s labels={dict(label_counts)} selected_pages={len(selected_pages)}",
                    flush=True,
                )
    finally:
        conn.close()

    write_jsonl(cand_path, rows)
    extract_selected_pages(selected_pages, page_path, args.rebuild_candidates)
    return rows, page_path


def extract_selected_pages(selected_pages, page_path, rebuild):
    if page_path.exists() and not rebuild:
        existing_ids = {row["id"] for row in read_jsonl(page_path)}
        if selected_pages <= existing_ids:
            print(f"[pages] Reusing extracted candidate pages: {page_path.name}", flush=True)
            return
        raise ValueError(f"Candidate page cache is incomplete: {page_path}")
    if page_path.exists():
        page_path.unlink()

    print(f"[pages] Extracting {len(selected_pages)} selected pages from full FEVER wiki zip", flush=True)
    start = time.time()
    found = 0
    selected_pages = set(selected_pages)
    with zipfile.ZipFile(WIKI_ZIP) as zf, page_path.open("w", encoding="utf-8") as out:
        for member in wiki_members():
            with zf.open(member) as raw:
                for line in raw:
                    data = json.loads(line)
                    page_id = data.get("id") or ""
                    if page_id not in selected_pages:
                        continue
                    out.write(
                        json.dumps(
                            {
                                "id": page_id,
                                "title": title_text(page_id),
                                "lines": data.get("lines") or "",
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    found += 1
                    if found % 50000 == 0:
                        elapsed = max(time.time() - start, 1e-6)
                        print(f"  extracted pages={found}/{len(selected_pages)} rate={found / elapsed:.1f}/s", flush=True)
    missing = sorted(selected_pages - {row["id"] for row in read_jsonl(page_path)})
    if missing:
        audit_path = page_path.with_suffix(".missing.json")
        write_text_replace(audit_path, json.dumps({"missing_pages": missing[:5000], "missing_count": len(missing)}, indent=2))
        print(f"[pages] Missing selected pages={len(missing)}; audit={audit_path}", flush=True)
    print(f"[pages] Done found={found} runtime_sec={time.time() - start:.1f}", flush=True)


def load_page_store(page_path):
    store = {}
    for row in read_jsonl(page_path):
        store[row["id"]] = row
    if not store:
        raise ValueError(f"Empty selected page store: {page_path}")
    return store


def parse_sentences(page):
    sentences = []
    for raw_line in (page.get("lines") or "").splitlines():
        parts = raw_line.split("\t")
        if len(parts) < 2:
            continue
        try:
            sent_id = int(parts[0])
        except ValueError:
            continue
        text = normalize_text(parts[1])
        if text:
            sentences.append(
                {
                    "page_id": page["id"],
                    "page_title": page.get("title") or title_text(page["id"]),
                    "sentence_id": sent_id,
                    "text": text,
                }
            )
    return sentences


def weighted_overlap(query_terms, doc_terms):
    if not query_terms:
        return 0.0
    doc = set(doc_terms)
    return sum(1.0 for t in query_terms if t in doc) / float(len(query_terms))


def bigram_overlap(query_terms, doc_terms):
    if len(query_terms) < 2:
        return 0.0
    q_bi = set(zip(query_terms, query_terms[1:]))
    d_bi = set(zip(doc_terms, doc_terms[1:]))
    if not q_bi:
        return 0.0
    return len(q_bi & d_bi) / float(len(q_bi))


def normalize_page_scores(page_scores):
    if not page_scores:
        return {}
    vals = [score for _, score in page_scores]
    lo = min(vals)
    hi = max(vals)
    if hi - lo < 1e-9:
        return {page: 1.0 for page, _ in page_scores}
    return {page: (score - lo) / (hi - lo) for page, score in page_scores}


def sentence_pool(claim_text, page_scores, page_store, sentence_pool_size):
    q_terms = tokenize(claim_text)
    q_term_set = set(q_terms)
    page_norm = normalize_page_scores(page_scores)
    candidates = []
    for rank, (page_id, raw_page_score) in enumerate(page_scores):
        page = page_store.get(page_id)
        if page is None:
            continue
        title_terms = tokenize(page.get("title") or page_id)
        title_cover = weighted_overlap(q_terms, title_terms)
        rank_prior = 1.0 / math.sqrt(rank + 1.0)
        for sent in parse_sentences(page):
            s_terms = tokenize(sent["text"])
            if not s_terms:
                continue
            overlap = weighted_overlap(q_terms, s_terms)
            exact = bigram_overlap(q_terms, s_terms)
            entity_cover = weighted_overlap(title_terms, q_term_set)
            length_penalty = 1.0 / math.sqrt(max(len(s_terms), 6) / 6.0)
            lexical = (2.2 * overlap + 0.7 * exact + 0.4 * title_cover + 0.2 * entity_cover) * length_penalty
            lexical += 0.25 * page_norm.get(page_id, 0.0) + 0.15 * rank_prior
            candidates.append(
                {
                    "page_id": page_id,
                    "sentence_id": sent["sentence_id"],
                    "text": sent["text"],
                    "lexical_score": float(lexical),
                    "title_cover": float(title_cover),
                    "rank_prior": float(rank_prior),
                    "page_score": float(raw_page_score),
                }
            )
    candidates.sort(key=lambda r: (-r["lexical_score"], r["page_id"], r["sentence_id"]))
    pool = candidates[:sentence_pool_size]
    page_counts = Counter(row["page_id"] for row in pool[: max(5, min(20, len(pool)))])
    denom = max(sum(page_counts.values()), 1)
    for row in pool:
        coherence = page_counts[row["page_id"]] / float(denom)
        row["trace_score"] = float(row["lexical_score"] + 0.35 * coherence + 0.20 * row["title_cover"] + 0.10 * row["rank_prior"])
        row["page_coherence"] = float(coherence)
    return pool


def top_sentences(pool, score_key, k):
    rows = sorted(pool, key=lambda r: (-r[score_key], r["page_id"], r["sentence_id"]))
    return rows[:k]


def bm25_sentence_rerank(pool, claim_text, k, k1=1.5, b=0.75):
    if not pool:
        return []
    q_terms = tokenize(claim_text)
    if not q_terms:
        return []
    docs = [
        tokenize(f"{row.get('page_id', '')} {row.get('text', '')}", keep_stop=False)
        for row in pool
    ]
    lengths = np.asarray([len(doc) for doc in docs], dtype=np.float32)
    avgdl = float(lengths.mean()) if len(lengths) else 1.0
    avgdl = max(avgdl, 1e-6)
    term_counts = [Counter(doc) for doc in docs]
    df = Counter()
    for doc in docs:
        df.update(set(doc))
    n_docs = max(len(docs), 1)
    idf_values = {
        term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
        for term, freq in df.items()
    }
    q_counter = Counter(q_terms)
    for idx, row in enumerate(pool):
        score = 0.0
        for term in q_counter:
            tf = term_counts[idx].get(term, 0)
            if tf <= 0:
                continue
            idf_value = idf_values.get(term, 0.0)
            denom = tf + k1 * (1.0 - b + b * float(lengths[idx]) / avgdl)
            score += idf_value * (tf * (k1 + 1.0) / max(denom, 1e-9))
        row["bm25_score"] = float(score)
    return top_sentences(pool, "bm25_score", k)


def trace_anchor_rerank(pool, k):
    anchored = []
    seen = set()
    for row in top_sentences(pool, "lexical_score", min(1, k)) + top_sentences(pool, "trace_score", k):
        key = (row["page_id"], row["sentence_id"])
        if key in seen:
            continue
        anchored.append(row)
        seen.add(key)
        if len(anchored) >= k:
            break
    return anchored


def normalized_row_values(rows, key):
    if not rows:
        return []
    vals = [float(row[key]) for row in rows]
    lo = min(vals)
    hi = max(vals)
    if hi - lo < 1e-9:
        return [1.0 for _ in vals]
    return [(val - lo) / (hi - lo) for val in vals]


def add_graph_bridge_scores(claim_text, external_pool, memory_pool):
    if not external_pool:
        return external_pool
    claim_terms = set(tokenize(claim_text))
    top_memory = top_sentences(memory_pool, "trace_score", min(8, len(memory_pool)))
    top_external = top_sentences(external_pool, "lexical_score", min(12, len(external_pool)))

    boundary_terms = set()
    anchor_pages = set()
    for row in top_memory:
        anchor_pages.add(row["page_id"])
        boundary_terms.update(tokenize(row["page_id"]))
        boundary_terms.update(tokenize(row["text"]))
    for row in top_external[:4]:
        anchor_pages.add(row["page_id"])
        boundary_terms.update(tokenize(row["page_id"]))
    if claim_terms:
        boundary_terms &= claim_terms
    if not boundary_terms:
        boundary_terms = claim_terms

    page_counts = Counter(row["page_id"] for row in top_external)
    page_share = {page: count / float(max(len(top_external), 1)) for page, count in page_counts.items()}
    lexical_norm = normalized_row_values(external_pool, "lexical_score")
    trace_norm = normalized_row_values(external_pool, "trace_score")
    page_norm = normalized_row_values(external_pool, "page_score")

    for row, lexical, trace, page in zip(external_pool, lexical_norm, trace_norm, page_norm):
        sent_id = max(int(row["sentence_id"]), 0)
        lead_prior = 1.0 / math.sqrt(sent_id + 1.0)
        lead1 = 1.0 if sent_id <= 1 else 0.0
        row_terms = set(tokenize(row["text"]))
        title_terms = set(tokenize(row["page_id"]))
        text_bridge = len((row_terms | title_terms) & boundary_terms) / float(max(len(boundary_terms), 1))
        page_bridge = page_share.get(row["page_id"], 0.0)
        anchor_bridge = 1.0 if row["page_id"] in anchor_pages else 0.0
        row["graph_bridge_score"] = float(
            0.58 * lexical
            + 0.30 * trace
            + 0.45 * page_bridge
            + 0.30 * text_bridge
            + 0.08 * anchor_bridge
            + 0.20 * lead_prior
            + 0.06 * lead1
            + 0.04 * page
        )
        row["boundary_only_score"] = float(
            0.50 * page_bridge
            + 0.35 * text_bridge
            + 0.15 * anchor_bridge
        )
    return external_pool


def boundary_only_rerank(external_pool, memory_pool, k):
    add_graph_bridge_scores("", external_pool, memory_pool)
    anchored = []
    seen = set()
    for row in top_sentences(external_pool, "boundary_only_score", k):
        key = (row["page_id"], row["sentence_id"])
        if key in seen:
            continue
        anchored.append(row)
        seen.add(key)
        if len(anchored) >= k:
            break
    return anchored


def random_rerank(pool, k, rng):
    if not pool:
        return []
    shuffled = list(pool)
    rng.shuffle(shuffled)
    anchored = []
    seen = set()
    for row in shuffled:
        key = (row["page_id"], row["sentence_id"])
        if key in seen:
            continue
        anchored.append(row)
        seen.add(key)
        if len(anchored) >= k:
            break
    return anchored


def graph_bridge_rerank(claim_text, external_pool, memory_pool, k):
    add_graph_bridge_scores(claim_text, external_pool, memory_pool)
    anchored = []
    seen = set()
    for row in top_sentences(external_pool, "lexical_score", min(1, k)) + top_sentences(external_pool, "graph_bridge_score", k):
        key = (row["page_id"], row["sentence_id"])
        if key in seen:
            continue
        anchored.append(row)
        seen.add(key)
        if len(anchored) >= k:
            break
    return anchored


def merge_sentence_pools(memory_pool, acquired_rows):
    merged = {}
    for row in memory_pool + acquired_rows:
        key = (row["page_id"], int(row["sentence_id"]))
        score = row.get("trace_score", row.get("lexical_score", 0.0))
        current = merged.get(key)
        current_score = -float("inf") if current is None else current.get("trace_score", current.get("lexical_score", 0.0))
        if score > current_score:
            merged[key] = row
    return sorted(merged.values(), key=lambda r: (-r["lexical_score"], r["page_id"], r["sentence_id"]))


def merge_page_scores(memory_pages, acquired_rows):
    scores = {}
    for page_id, score in memory_pages:
        scores[page_id] = max(scores.get(page_id, -float("inf")), float(score))
    for row in acquired_rows:
        page_id = row["page_id"]
        scores[page_id] = max(scores.get(page_id, -float("inf")), float(row.get("page_score", 0.0)))
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


def support_features(pool, page_scores):
    if pool:
        best_lex = max(row["lexical_score"] for row in pool)
        mean_top = float(np.mean([row["lexical_score"] for row in top_sentences(pool, "lexical_score", min(5, len(pool)))]))
        best_trace = max(row["trace_score"] for row in pool)
        top_rows = top_sentences(pool, "trace_score", min(5, len(pool)))
        top_page_share = Counter(row["page_id"] for row in top_rows).most_common(1)[0][1] / float(len(top_rows))
        mean_title_cover = float(np.mean([row["title_cover"] for row in top_rows]))
        mean_coherence = float(np.mean([row["page_coherence"] for row in top_rows]))
    else:
        best_lex = 0.0
        mean_top = 0.0
        best_trace = 0.0
        top_page_share = 0.0
        mean_title_cover = 0.0
        mean_coherence = 0.0
    best_page = page_scores[0][1] if page_scores else 0.0
    mean_page = float(np.mean([score for _, score in page_scores[: min(5, len(page_scores))]])) if page_scores else 0.0
    return np.asarray(
        [best_lex, mean_top, best_trace, top_page_share, mean_title_cover, mean_coherence, best_page, mean_page],
        dtype=np.float32,
    )


FEATURE_NAMES = [
    "memory_best_lexical",
    "memory_top5_lexical_mean",
    "memory_best_trace",
    "memory_top_page_share",
    "memory_title_cover",
    "memory_page_coherence",
    "memory_best_page_score",
    "memory_top5_page_score_mean",
    "external_best_lexical",
    "external_top5_lexical_mean",
    "external_best_trace",
    "external_top_page_share",
    "external_title_cover",
    "external_page_coherence",
    "external_best_page_score",
    "external_top5_page_score_mean",
    "gain_best_lexical",
    "gain_top5_lexical",
    "gain_trace",
    "gain_page_score",
    "coherent_gain",
    "max_coherent_gain",
]

SEMANTIC_INDICES = [0, 1, 6, 7, 8, 9, 14, 15, 16, 17, 19]
EXTERNAL_ONLY_INDICES = [8, 9, 14, 15]
GAIN_ONLY_INDICES = [16, 17, 19]
LEXICAL_GAIN_INDICES = [16, 17]
TRACE_COHERENCE_GAIN_INDICES = [18, 20, 21]
PAGE_GAIN_INDICES = [19]
TRACE_AKA_INDICES = SEMANTIC_INDICES + [21]
TRACE_NO_STRUCTURE_INDICES = SEMANTIC_INDICES

FEVER_BOUNDARY_CONTRAST_FEATURE_NAMES = [
    "boundary_gain_best_x_memory_coherence_gap",
    "boundary_gain_top5_x_memory_coherence_gap",
    "boundary_gain_trace_x_memory_coherence_gap",
    "boundary_gain_page_x_memory_coherence_gap",
    "boundary_coherent_gain_x_memory_coherence_gap",
    "boundary_max_coherent_gain_x_memory_coherence_gap",
    "boundary_gain_trace_x_external_coherence",
    "boundary_gain_page_x_external_coherence",
]


def combined_features(memory_feats, external_feats):
    gain_best = external_feats[0] - memory_feats[0]
    gain_top = external_feats[1] - memory_feats[1]
    gain_trace = external_feats[2] - memory_feats[2]
    gain_page = external_feats[6] - memory_feats[6]
    coherent_gain = gain_trace * (0.5 + external_feats[5])
    max_coherent_gain = max(gain_best, gain_trace)
    return np.concatenate(
        [
            memory_feats,
            external_feats,
            np.asarray([gain_best, gain_top, gain_trace, gain_page, coherent_gain, max_coherent_gain], dtype=np.float32),
        ]
    )


def fever_boundary_contrast_feature_names():
    return list(FEVER_BOUNDARY_CONTRAST_FEATURE_NAMES)


def fever_boundary_contrast_feature_indices(raw_width):
    raw_width = int(raw_width)
    return list(range(raw_width, raw_width + len(FEVER_BOUNDARY_CONTRAST_FEATURE_NAMES)))


def augment_fever_boundary_contrast(features):
    features = np.asarray(features, dtype=np.float32)
    was_vector = features.ndim == 1
    if was_vector:
        features = features.reshape(1, -1)
    if features.ndim != 2:
        raise ValueError("FEVER features must be a vector or matrix.")
    if features.shape[1] < len(FEATURE_NAMES):
        raise ValueError("FEVER boundary contrast augmentation requires the base evidence feature dictionary.")
    memory_coherence_gap = 1.0 - np.clip(features[:, 5], 0.0, 1.0)
    external_coherence = np.clip(features[:, 13], 0.0, 1.0)
    gain_best = features[:, 16]
    gain_top = features[:, 17]
    gain_trace = features[:, 18]
    gain_page = features[:, 19]
    coherent_gain = features[:, 20]
    max_coherent_gain = features[:, 21]
    contrast = np.column_stack(
        [
            gain_best * memory_coherence_gap,
            gain_top * memory_coherence_gap,
            gain_trace * memory_coherence_gap,
            gain_page * memory_coherence_gap,
            coherent_gain * memory_coherence_gap,
            max_coherent_gain * memory_coherence_gap,
            gain_trace * external_coherence,
            gain_page * external_coherence,
        ]
    ).astype(np.float32)
    augmented = np.hstack([features, contrast])
    return augmented[0] if was_vector else augmented


def split_indices(n, seed, val_ratio):
    if n < 2:
        raise ValueError("Need at least two FEVER claims for validation/test split.")
    rng = random.Random(seed)
    indices = list(range(n))
    rng.shuffle(indices)
    split = max(1, min(n - 1, int(n * val_ratio)))
    return set(indices[:split]), set(indices[split:])


def fit_lr(features, labels, val_indices, feature_indices):
    train_idx = sorted(val_indices)
    x = features[train_idx][:, feature_indices]
    y = labels[train_idx]
    if len(set(y.tolist())) != 2:
        raise ValueError("Validation split must contain both ID and external-OOD labels.")
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=0)
    clf.fit(x_scaled, y)
    return scaler, clf, feature_indices


def lr_scores(model, features):
    scaler, clf, idx = model
    return clf.predict_proba(scaler.transform(features[:, idx]))[:, 1]


def sigmoid(x):
    x = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


def fit_feature_normalizer(features):
    features = np.asarray(features, dtype=np.float32)
    mean = features.mean(axis=0)
    std = features.std(axis=0)
    std[std < 1e-6] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def gap_z(values, normalizer, idx, high_is_gap=True):
    mean, std = normalizer
    z = (np.asarray(values, dtype=np.float32) - mean[idx]) / std[idx]
    return z if high_is_gap else -z


def fever_multiplicative_aka_scores(features, normalizer):
    features = np.asarray(features, dtype=np.float32)
    current_gap = sigmoid(
        np.mean(
            np.vstack(
                [
                    gap_z(features[:, 0], normalizer, 0, False),
                    gap_z(features[:, 1], normalizer, 1, False),
                    gap_z(features[:, 6], normalizer, 6, False),
                    gap_z(features[:, 7], normalizer, 7, False),
                ]
            ),
            axis=0,
        )
    )
    acquisition_gain = sigmoid(
        np.mean(
            np.vstack(
                [
                    gap_z(features[:, 16], normalizer, 16, True),
                    gap_z(features[:, 17], normalizer, 17, True),
                    gap_z(features[:, 19], normalizer, 19, True),
                ]
            ),
            axis=0,
        )
    )
    bridge_coherence = sigmoid(
        np.mean(
            np.vstack(
                [
                    gap_z(features[:, 13], normalizer, 13, True),
                    gap_z(features[:, 20], normalizer, 20, True),
                    gap_z(features[:, 21], normalizer, 21, True),
                ]
            ),
            axis=0,
        )
    )
    return current_gap * acquisition_gain * bridge_coherence


def fit_mahalanobis(features, labels, val_indices, feature_indices):
    train_idx = sorted(i for i in val_indices if int(labels[i]) == 0)
    if len(train_idx) < 2:
        raise ValueError("Mahalanobis baseline needs at least two validation ID examples.")
    x = features[train_idx][:, feature_indices]
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)
    lw = LedoitWolf().fit(x_scaled)
    return scaler, lw.location_, lw.precision_, feature_indices


def mahalanobis_scores(model, features):
    scaler, location, precision, idx = model
    x = scaler.transform(features[:, idx])
    diff = x - location
    return np.einsum("ij,jk,ik->i", diff, precision, diff)


class DropoutOODNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout_p):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fit_mc_dropout(features, labels, val_indices, feature_indices, seed, hidden_dim, dropout_p, epochs, lr):
    train_idx = sorted(val_indices)
    x = features[train_idx][:, feature_indices]
    y = labels[train_idx].astype(np.float32)
    if len(set(y.tolist())) != 2:
        raise ValueError("MC Dropout detector needs both ID and external-OOD labels.")
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x).astype(np.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = DropoutOODNet(x_scaled.shape[1], hidden_dim, dropout_p).to(device)
    x_tensor = torch.from_numpy(x_scaled).to(device)
    y_tensor = torch.from_numpy(y).to(device)
    pos = float((y == 1.0).sum())
    neg = float((y == 0.0).sum())
    pos_weight = torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    model.train()
    for epoch in range(epochs):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(x_tensor), y_tensor)
        loss.backward()
        opt.step()
        if (epoch + 1) % max(epochs // 4, 1) == 0:
            print(f"  mc-dropout epoch={epoch + 1}/{epochs} loss={float(loss.detach().cpu()):.4f}", flush=True)
    return scaler, model, feature_indices, device


def mc_dropout_scores(model_tuple, features, samples):
    scaler, model, idx, device = model_tuple
    x = scaler.transform(features[:, idx]).astype(np.float32)
    x_tensor = torch.from_numpy(x).to(device)
    probs = []
    model.train()
    with torch.no_grad():
        for _ in range(samples):
            probs.append(torch.sigmoid(model(x_tensor)).detach().cpu().numpy())
    arr = np.vstack(probs)
    mean = arr.mean(axis=0)
    var = arr.var(axis=0)
    entropy = -(mean * np.log(mean + 1e-8) + (1.0 - mean) * np.log(1.0 - mean + 1e-8))
    return mean, var, entropy


def fpr_at_95_tpr(labels, scores):
    fpr, tpr, _ = roc_curve(labels, scores)
    mask = tpr >= 0.95
    if not np.any(mask):
        return 1.0
    return float(np.min(fpr[mask]))


def detection_rows(labels, test_indices, method_scores):
    idx = sorted(test_indices)
    y = labels[idx]
    rows = []
    for method, scores in method_scores.items():
        s = np.asarray(scores, dtype=np.float32)[idx]
        rows.append(
            {
                "method": method,
                "overall_auroc": roc_auc_score(y, s),
                "overall_fpr95": fpr_at_95_tpr(y, s),
                "test_claims": len(idx),
                "test_id": int((y == 0).sum()),
                "test_external_ood": int((y == 1).sum()),
            }
        )
    return rows


def expected_calibration_error(labels, probs, bins=10):
    labels = np.asarray(labels, dtype=np.float32)
    probs = np.asarray(probs, dtype=np.float32)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi >= 1.0:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        if not np.any(mask):
            continue
        confidence = float(np.mean(probs[mask]))
        accuracy = float(np.mean(labels[mask]))
        ece += float(np.mean(mask)) * abs(confidence - accuracy)
    return ece


def uncertainty_rows(labels, test_indices, probs, variances, entropies):
    idx = sorted(test_indices)
    y = np.asarray(labels, dtype=np.float32)[idx]
    p = np.asarray(probs, dtype=np.float32)[idx]
    v = np.asarray(variances, dtype=np.float32)[idx]
    h = np.asarray(entropies, dtype=np.float32)[idx]
    pred = (p >= 0.5).astype(np.float32)
    errors = (pred != y).astype(np.float32)
    if len(set(errors.tolist())) == 2:
        entropy_error_auroc = roc_auc_score(errors, h)
        variance_error_auroc = roc_auc_score(errors, v)
    else:
        entropy_error_auroc = 0.0
        variance_error_auroc = 0.0
    return [
        {
            "method": "GARDEN-UQ",
            "overall_auroc": roc_auc_score(y, p),
            "overall_fpr95": fpr_at_95_tpr(y, p),
            "brier": float(np.mean((p - y) ** 2)),
            "ece_10": expected_calibration_error(y, p, 10),
            "mean_entropy": float(np.mean(h)),
            "mean_variance": float(np.mean(v)),
            "entropy_error_auroc": float(entropy_error_auroc),
            "variance_error_auroc": float(variance_error_auroc),
            "test_claims": len(idx),
            "test_errors_at_0p5": int(errors.sum()),
        }
    ]


def uncertainty_triage_rows(labels, val_indices, test_indices, detector_scores, variances, entropies):
    val_idx = sorted(val_indices)
    test_idx = sorted(test_indices)
    labels_arr = np.asarray(labels, dtype=np.int64)
    scores_arr = np.asarray(detector_scores, dtype=np.float32)
    threshold = select_operating_threshold(scores_arr[val_idx], labels_arr[val_idx])
    y = labels_arr[test_idx]
    preds = (scores_arr[test_idx] >= threshold).astype(np.int64)
    errors = (preds != y).astype(np.int64)
    total_errors = int(errors.sum())
    base_error_rate = float(errors.mean()) if len(errors) else 0.0
    rows = []
    for metric, values in [
        ("entropy", entropies),
        ("variance", variances),
    ]:
        unc = np.asarray(values, dtype=np.float32)[test_idx]
        if total_errors > 0 and len(set(errors.tolist())) == 2:
            error_auroc = float(roc_auc_score(errors, unc))
        else:
            error_auroc = 0.0
        order = np.argsort(-unc)
        for defer_rate in [0.10, 0.20]:
            n_defer = max(1, int(math.ceil(float(defer_rate) * len(test_idx))))
            defer_mask = np.zeros(len(test_idx), dtype=bool)
            defer_mask[order[:n_defer]] = True
            keep_mask = ~defer_mask
            deferred_errors = int(errors[defer_mask].sum())
            retained_errors = int(errors[keep_mask].sum())
            retained_error_rate = float(errors[keep_mask].mean()) if keep_mask.any() else 0.0
            defer_error_rate = float(errors[defer_mask].mean()) if defer_mask.any() else 0.0
            rows.append(
                {
                    "detector": "GARDEN",
                    "uncertainty_metric": metric,
                    "defer_rate": float(defer_rate),
                    "threshold": float(threshold),
                    "test_units": len(test_idx),
                    "test_errors": total_errors,
                    "base_error_rate": base_error_rate,
                    "deferred_units": int(defer_mask.sum()),
                    "deferred_errors": deferred_errors,
                    "error_capture_rate": float(deferred_errors / total_errors) if total_errors else 0.0,
                    "defer_error_rate": defer_error_rate,
                    "retained_units": int(keep_mask.sum()),
                    "retained_errors": retained_errors,
                    "retained_error_rate": retained_error_rate,
                    "retained_accuracy": float(1.0 - retained_error_rate),
                    "error_rate_reduction": float(base_error_rate - retained_error_rate),
                    "error_auroc": error_auroc,
                }
            )
    return rows


def evidence_covered(gold_groups, predicted_pairs):
    predicted = set(predicted_pairs)
    for group in gold_groups:
        if set((page, int(sent)) for page, sent in group) <= predicted:
            return True
    return False


def evidence_hit(gold_groups, predicted_pairs):
    predicted = set(predicted_pairs)
    gold = {(page, int(sent)) for group in gold_groups for page, sent in group}
    return bool(gold & predicted)


def page_hit(gold_pages, predicted_pages):
    return bool(set(gold_pages) & set(predicted_pages))


def retrieval_rows(candidate_rows, test_indices, retrievals, top_k):
    idx = sorted(test_indices)
    rows = []
    for method, per_claim in retrievals.items():
        all_page_hits = []
        all_sent_hits = []
        all_set_hits = []
        ood_page_hits = []
        ood_sent_hits = []
        ood_set_hits = []
        for i in idx:
            row = candidate_rows[i]
            preds = per_claim[i]
            pred_pairs = [(p["page_id"], int(p["sentence_id"])) for p in preds[:top_k]]
            pred_pages = [p["page_id"] for p in preds[:top_k]]
            ph = page_hit(row["gold_pages"], pred_pages)
            sh = evidence_hit(row["gold_groups"], pred_pairs)
            eh = evidence_covered(row["gold_groups"], pred_pairs)
            all_page_hits.append(ph)
            all_sent_hits.append(sh)
            all_set_hits.append(eh)
            if row["label_type"] == "external_ood":
                ood_page_hits.append(ph)
                ood_sent_hits.append(sh)
                ood_set_hits.append(eh)
        rows.append(
            {
                "method": method,
                f"all_page_hit_at_{top_k}": float(np.mean(all_page_hits)),
                f"all_sentence_hit_at_{top_k}": float(np.mean(all_sent_hits)),
                f"all_evidence_set_recall_at_{top_k}": float(np.mean(all_set_hits)),
                f"ood_page_hit_at_{top_k}": float(np.mean(ood_page_hits)),
                f"ood_sentence_hit_at_{top_k}": float(np.mean(ood_sent_hits)),
                f"ood_evidence_set_recall_at_{top_k}": float(np.mean(ood_set_hits)),
                "test_claims": len(idx),
                "test_external_ood": len(ood_page_hits),
            }
        )
    return rows


def integration_rows(candidate_rows, test_indices, memory_pools, retrievals, retrieval_key, top_k, before_scores, after_scores):
    idx = sorted(test_indices)
    all_drops = []
    ood_drops = []
    id_drops = []
    covered_drops = []
    uncovered_drops = []
    ood_resolved = []
    id_resolved = []
    for i in idx:
        row = candidate_rows[i]
        memory_pool = memory_pools[i]
        acquired = retrievals[retrieval_key][i]
        merged_pool = merge_sentence_pools(memory_pool, acquired)
        preds = merged_pool[:top_k]
        pred_pairs = [(p["page_id"], int(p["sentence_id"])) for p in preds]
        covered = evidence_covered(row["gold_groups"], pred_pairs)
        drop = float(before_scores[i] - after_scores[i])
        all_drops.append(drop)
        if row["label_type"] == "external_ood":
            ood_drops.append(drop)
            ood_resolved.append(covered)
            if covered:
                covered_drops.append(drop)
            else:
                uncovered_drops.append(drop)
        else:
            id_drops.append(drop)
            id_resolved.append(covered)
    return [
        {
            "method": f"{retrieval_key}-integration",
            "all_mean_ood_score_before": float(np.mean([before_scores[i] for i in idx])),
            "all_mean_ood_score_after": float(np.mean([after_scores[i] for i in idx])),
            "all_mean_ood_score_drop": float(np.mean(all_drops)),
            "id_mean_ood_score_before": float(np.mean([before_scores[i] for i in idx if candidate_rows[i]["label_type"] == "id"])),
            "id_mean_ood_score_after": float(np.mean([after_scores[i] for i in idx if candidate_rows[i]["label_type"] == "id"])),
            "id_mean_ood_score_drop": float(np.mean(id_drops)) if id_drops else 0.0,
            "ood_mean_ood_score_before": float(np.mean([before_scores[i] for i in idx if candidate_rows[i]["label_type"] == "external_ood"])),
            "ood_mean_ood_score_after": float(np.mean([after_scores[i] for i in idx if candidate_rows[i]["label_type"] == "external_ood"])),
            "ood_mean_ood_score_drop": float(np.mean(ood_drops)),
            f"id_resolved_evidence_set_at_{top_k}": float(np.mean(id_resolved)) if id_resolved else 1.0,
            f"ood_resolved_evidence_set_at_{top_k}": float(np.mean(ood_resolved)),
            "covered_ood_mean_score_drop": float(np.mean(covered_drops)) if covered_drops else 0.0,
            "uncovered_ood_mean_score_drop": float(np.mean(uncovered_drops)) if uncovered_drops else 0.0,
            "test_claims": len(idx),
            "test_external_ood": len(ood_drops),
        }
    ]


def exact_mcnemar_p(garden_only, semantic_only):
    n = int(garden_only) + int(semantic_only)
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(garden_only, semantic_only) + 1)) / float(2 ** n)
    return float(min(1.0, 2.0 * tail))


def integration_success_at_budget(candidate_row, memory_pool, acquired_rows, acquire_budget, eval_top_k):
    merged_pool = merge_sentence_pools(memory_pool, acquired_rows[:acquire_budget])
    preds = merged_pool[:eval_top_k]
    pred_pairs = [(p["page_id"], int(p["sentence_id"])) for p in preds]
    return bool(evidence_covered(candidate_row["gold_groups"], pred_pairs))


def acquisition_budget_rows(candidate_rows, test_indices, memory_pools, retrievals, top_k):
    method_keys = {
        "Random insertion": "Random",
        "Semantic-nearest insertion": "Semantic",
        "GARDEN insertion": "GARDEN-GraphBridge",
    }
    budgets = list(range(1, int(top_k) + 1))
    success = {
        method: {budget: [] for budget in budgets}
        for method in method_keys
    }
    idx = sorted(test_indices)
    for i in idx:
        row = candidate_rows[i]
        if row["label_type"] != "external_ood":
            continue
        memory_pool = memory_pools[i]
        for method, retrieval_key in method_keys.items():
            acquired = retrievals[retrieval_key][i]
            for budget in budgets:
                success[method][budget].append(
                    integration_success_at_budget(row, memory_pool, acquired, budget, top_k)
                )

    budget_rows = []
    for budget in budgets:
        for method in method_keys:
            values = success[method][budget]
            n = len(values)
            estimate = float(np.mean(values)) if values else 0.0
            lo, hi = wilson_interval(estimate, n)
            budget_rows.append(
                {
                    "budget": budget,
                    "method": method,
                    "metric": f"ood_resolved_evidence_set_at_{top_k}",
                    "n": n,
                    "estimate": f"{estimate:.6f}",
                    "wilson95_low": f"{lo:.6f}",
                    "wilson95_high": f"{hi:.6f}",
                }
            )

    paired_rows = []
    for budget in budgets:
        garden_values = success["GARDEN insertion"][budget]
        semantic_values = success["Semantic-nearest insertion"][budget]
        both = garden_only = semantic_only = neither = 0
        for garden_ok, semantic_ok in zip(garden_values, semantic_values):
            if garden_ok and semantic_ok:
                both += 1
            elif garden_ok:
                garden_only += 1
            elif semantic_ok:
                semantic_only += 1
            else:
                neither += 1
        n = len(garden_values)
        garden_estimate = float(np.mean(garden_values)) if garden_values else 0.0
        semantic_estimate = float(np.mean(semantic_values)) if semantic_values else 0.0
        paired_rows.append(
            {
                "budget": budget,
                "n": n,
                "garden_coverage": f"{garden_estimate:.6f}",
                "semantic_coverage": f"{semantic_estimate:.6f}",
                "coverage_diff": f"{garden_estimate - semantic_estimate:.6f}",
                "both_success": both,
                "garden_only_success": garden_only,
                "semantic_only_success": semantic_only,
                "neither_success": neither,
                "mcnemar_p": f"{exact_mcnemar_p(garden_only, semantic_only):.12g}",
            }
        )
    return budget_rows, paired_rows


def wilson_interval(p, n, z=1.96):
    if n <= 0:
        raise ValueError("Wilson interval requires a positive sample count")
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return center - half, center + half


def acquisition_interval_rows(retrieval_result_rows, integration_result_rows, top_k):
    rows = []
    retrieval_names = {
        "BM25-Sentence": "BM25-Sentence",
        "External-SentenceLexical": "Query only",
        "Boundary-only": "Boundary only",
        "GARDEN-rerank": "GARDEN rerank",
        "GARDEN-GraphBridge": "GARDEN GraphBridge",
    }
    for row in retrieval_result_rows:
        method = row["method"]
        if method not in retrieval_names:
            continue
        metric = f"ood_evidence_set_recall_at_{top_k}"
        estimate = float(row[metric])
        n = int(row["test_external_ood"])
        lo, hi = wilson_interval(estimate, n)
        rows.append(
            {
                "section": "retrieval",
                "method": retrieval_names[method],
                "metric": metric,
                "n": n,
                "estimate": f"{estimate:.6f}",
                "wilson95_low": f"{lo:.6f}",
                "wilson95_high": f"{hi:.6f}",
                "source_file": "fever_external_acquisition_retrieval_results.csv",
            }
        )

    integration_names = {
        "Random-integration": "Random insertion",
        "Semantic-integration": "Semantic-nearest insertion",
        "GARDEN-GraphBridge-integration": "GARDEN insertion",
    }
    for row in integration_result_rows:
        method = row["method"]
        if method not in integration_names:
            continue
        metric = f"ood_resolved_evidence_set_at_{top_k}"
        estimate = float(row[metric])
        n = int(row["test_external_ood"])
        lo, hi = wilson_interval(estimate, n)
        rows.append(
            {
                "section": "integration",
                "method": integration_names[method],
                "metric": metric,
                "n": n,
                "estimate": f"{estimate:.6f}",
                "wilson95_low": f"{lo:.6f}",
                "wilson95_high": f"{hi:.6f}",
                "source_file": "fever_external_acquisition_integration_results.csv",
            }
        )
    return rows


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        return path
    except PermissionError:
        alt = path.with_name(f"{path.stem}_{time.strftime('%Y%m%d_%H%M%S')}{path.suffix}")
        with alt.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Permission denied for {path}; wrote {alt} instead.", flush=True)
        return alt


def write_text_replace(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("w", encoding="utf-8") as f:
            f.write(text)
        return path
    except PermissionError:
        alt = path.with_name(f"{path.stem}_{time.strftime('%Y%m%d_%H%M%S')}{path.suffix}")
        with alt.open("w", encoding="utf-8") as f:
            f.write(text)
        print(f"Permission denied for {path}; wrote {alt} instead.", flush=True)
        return alt


def run(args):
    start = time.time()
    raw_requirements()
    build_title_index(args.rebuild_title_index)

    print("[1/7] Loading FEVER claims and defining current memory", flush=True)
    train_claims = load_claims(TRAIN_PATH)
    dev_claims = load_claims(DEV_PATH, args.limit_dev_claims)
    memory_pages, train_page_counts = select_memory_pages(train_claims, args.memory_page_budget)
    label_counts = Counter(claim_label_type(c, memory_pages) for c in dev_claims)
    if len(label_counts) != 2:
        raise ValueError(f"FEVER memory split must contain both ID and external-OOD claims, got {dict(label_counts)}")
    print(
        f"train_claims={len(train_claims)} dev_claims={len(dev_claims)} "
        f"memory_pages={len(memory_pages)} labels={dict(label_counts)}",
        flush=True,
    )

    print("[2/7] Retrieving equal-budget current-memory and external Wikipedia candidates", flush=True)
    candidate_rows, page_path = build_candidates(args, dev_claims, memory_pages)
    page_store = load_page_store(page_path)
    missing_candidate_pages = 0
    for row in candidate_rows:
        missing_candidate_pages += sum(1 for page_id, _ in row["external_pages"] + row["memory_pages"] if page_id not in page_store)
    if missing_candidate_pages:
        print(f"[audit] candidate page references missing from extracted store={missing_candidate_pages}", flush=True)

    print("[3/7] Building sentence evidence pools and acquisition features", flush=True)
    features = []
    labels = []
    retrievals = {
        "BM25-Sentence": [],
        "External-SentenceLexical": [],
        "Boundary-only": [],
        "GARDEN-rerank": [],
        "GARDEN-GraphBridge": [],
        "Memory-SentenceLexical": [],
        "Random": [],
        "Semantic": [],
    }
    pair_rows = []
    integrated_features_graphbridge = []
    integrated_features_random = []
    integrated_features_semantic = []
    memory_pools = []
    rng = random.Random(args.seed)
    for idx, row in enumerate(candidate_rows, 1):
        memory_pool = sentence_pool(row["claim"], row["memory_pages"], page_store, args.sentence_pool)
        memory_pools.append(memory_pool)
        external_pool = sentence_pool(row["claim"], row["external_pages"], page_store, args.sentence_pool)
        memory_feats = support_features(memory_pool, row["memory_pages"])
        external_feats = support_features(external_pool, row["external_pages"])
        feat = combined_features(memory_feats, external_feats)
        features.append(feat)
        labels.append(int(row["ood_label"]))
        retrievals["BM25-Sentence"].append(bm25_sentence_rerank(external_pool, row["claim"], args.evidence_top_k))
        retrievals["External-SentenceLexical"].append(top_sentences(external_pool, "lexical_score", args.evidence_top_k))
        retrievals["Boundary-only"].append(boundary_only_rerank(external_pool, memory_pool, args.evidence_top_k))
        retrievals["GARDEN-rerank"].append(trace_anchor_rerank(external_pool, args.evidence_top_k))
        graphbridge_rows = graph_bridge_rerank(row["claim"], external_pool, memory_pool, args.evidence_top_k)
        retrievals["GARDEN-GraphBridge"].append(graphbridge_rows)
        retrievals["Memory-SentenceLexical"].append(top_sentences(memory_pool, "lexical_score", args.evidence_top_k))
        semantic_rows = top_sentences(external_pool, "lexical_score", args.evidence_top_k)
        random_rows_list = random_rerank(external_pool, args.evidence_top_k, rng)
        retrievals["Random"].append(random_rows_list)
        retrievals["Semantic"].append(semantic_rows)

        for acquired, integrated_list in [
            (graphbridge_rows, integrated_features_graphbridge),
            (random_rows_list, integrated_features_random),
            (semantic_rows, integrated_features_semantic),
        ]:
            integrated_memory_pool = merge_sentence_pools(memory_pool, acquired)
            integrated_memory_pages = merge_page_scores(row["memory_pages"], acquired)
            integrated_memory_feats = support_features(integrated_memory_pool, integrated_memory_pages)
            integrated_list.append(combined_features(integrated_memory_feats, external_feats))
        if args.write_pair_scores:
            pair = {
                "claim_index": idx - 1,
                "claim_id": row["id"],
                "label_type": row["label_type"],
                "ood_label": int(row["ood_label"]),
                "claim": row["claim"],
                "external_top_page": row["external_pages"][0][0] if row["external_pages"] else "",
                "memory_top_page": row["memory_pages"][0][0] if row["memory_pages"] else "",
                "gold_pages": "|".join(row["gold_pages"]),
            }
            pair.update({name: float(value) for name, value in zip(FEATURE_NAMES, feat)})
            pair_rows.append(pair)
        if idx % 1000 == 0:
            print(f"  featurized {idx}/{len(candidate_rows)} claims", flush=True)
    features = np.vstack(features)
    integrated_features_graphbridge = np.vstack(integrated_features_graphbridge)
    integrated_features_random = np.vstack(integrated_features_random)
    integrated_features_semantic = np.vstack(integrated_features_semantic)
    labels = np.asarray(labels, dtype=np.int64)

    print("[4/7] Fitting equal-budget FEVER OOD detectors", flush=True)
    val_indices, test_indices = split_indices(len(candidate_rows), args.seed, args.val_ratio)
    feature_normalizer = fit_feature_normalizer(features[sorted(val_indices)])

    garden_features = augment_fever_boundary_contrast(features)
    boundary_contrast_indices = fever_boundary_contrast_feature_indices(features.shape[1])

    print("[4.5/7] Adaptive Component Activation (ACA)", flush=True)
    from garden_adaptive_core import (
        adaptive_component_selection_exhaustive,
        incremental_ood_simulation,
        select_garden_detector_family,
    )

    fever_components = {
        "semantic": [0, 1, 6, 7, 8, 9, 14, 15],
        "lexical_gain": LEXICAL_GAIN_INDICES,
        "trace_coherence_gain": TRACE_COHERENCE_GAIN_INDICES,
        "page_gain": PAGE_GAIN_INDICES,
        "boundary_contrast": boundary_contrast_indices,
    }
    evidence_union_heads = {
        "semantic": [0, 1, 6, 7],
        "boundary": [3, 4, 5],
        "external": sorted(
            set(
                [8, 9, 11, 12, 13, 14, 15]
                + LEXICAL_GAIN_INDICES
                + TRACE_COHERENCE_GAIN_INDICES
                + PAGE_GAIN_INDICES
                + boundary_contrast_indices
            )
        ),
    }
    evidence_margin_specs = {
        "semantic": [(0, -1), (1, -1), (6, -1), (7, -1)],
        "boundary": [(3, -1), (4, -1), (5, -1)],
        "external": (
            [(8, 1), (9, 1), (11, 1), (12, 1), (13, 1), (14, 1), (15, 1)]
            + [(idx, 1) for idx in LEXICAL_GAIN_INDICES + TRACE_COHERENCE_GAIN_INDICES + PAGE_GAIN_INDICES]
            + [(idx, 1) for idx in boundary_contrast_indices]
        ),
    }
    val_sorted = sorted(val_indices)
    val_types = ["id" if labels[i] == 0 else "external_ood" for i in val_sorted]
    aca_names, aca_indices, aca_score, aca_history = adaptive_component_selection_exhaustive(
        garden_features[val_sorted],
        labels[val_sorted],
        val_types,
        fever_components,
        base="auto",
        criterion="joint_weighted",
    )
    print(f"ACA selected components: {aca_names} (val_score={aca_score:.4f})", flush=True)
    selection_margin = 0.01
    garden_score_fn, garden_selection, garden_candidate_metrics = select_garden_detector_family(
        garden_features[val_sorted],
        labels[val_sorted],
        val_types,
        fever_components,
        aca_names,
        aca_indices,
        criterion="joint_weighted",
        selection_margin=selection_margin,
        evidence_union_heads=None,
        evidence_margin_specs=None,
    )
    for cand_name, cand in garden_candidate_metrics.items():
        print(
            f"[GARDEN] candidate={cand_name} selection={cand['selection_score']:.4f} "
            f"overall={cand['overall_auroc']:.4f} joint={cand['joint_ood_auroc']:.4f}",
            flush=True,
        )
    print(
        f"[GARDEN] selected={garden_selection['key']} "
        f"margin={garden_selection['selection_margin']:.4f}",
        flush=True,
    )
    garden_aca_scores = garden_score_fn(garden_features)

    print("[4.6/7] Training GARDEN-UQ uncertainty estimator", flush=True)
    mc_dropout = fit_mc_dropout(
        garden_features,
        labels,
        val_indices,
        garden_selection["feature_indices"],
        args.seed,
        args.mc_dropout_hidden,
        args.mc_dropout_p,
        args.mc_dropout_epochs,
        args.mc_dropout_lr,
    )
    mc_mean, mc_var, mc_entropy = mc_dropout_scores(mc_dropout, garden_features, args.mc_dropout_samples)

    lr_trace = fit_lr(features, labels, val_indices, TRACE_AKA_INDICES)
    lr_semantic = fit_lr(features, labels, val_indices, SEMANTIC_INDICES)
    lr_external = fit_lr(features, labels, val_indices, EXTERNAL_ONLY_INDICES)
    lr_gain = fit_lr(features, labels, val_indices, GAIN_ONLY_INDICES)
    lr_no_structure = fit_lr(features, labels, val_indices, TRACE_NO_STRUCTURE_INDICES)
    mahalanobis_semantic = fit_mahalanobis(features, labels, val_indices, SEMANTIC_INDICES)

    method_scores = {
        "Current-Memory-MaxLexical": -features[:, 0],
        "Current-Memory-TopKLexical": -features[:, 1],
        "External-MaxLexical": features[:, 8],
        "Acquisition-Gain": features[:, 16],
        "Mahalanobis": mahalanobis_scores(mahalanobis_semantic, features),
        "External-Only-LR": lr_scores(lr_external, features),
        "TRACE-semantic": lr_scores(lr_semantic, features),
        "TRACE-AKA": lr_scores(lr_trace, features),
        "TRACE-AKA-no-structure": lr_scores(lr_no_structure, features),
        "TRACE-AKA-gain-only": lr_scores(lr_gain, features),
        "GARDEN": garden_aca_scores,
    }

    print("[5/7] Evaluating detection and evidence acquisition", flush=True)
    det_rows = detection_rows(labels, test_indices, method_scores)
    unc_rows = uncertainty_rows(labels, test_indices, mc_mean, mc_var, mc_entropy)
    triage_rows = uncertainty_triage_rows(
        labels,
        val_indices,
        test_indices,
        method_scores["GARDEN"],
        mc_var,
        mc_entropy,
    )
    ret_rows = retrieval_rows(candidate_rows, test_indices, retrievals, args.evidence_top_k)
    int_rows = []
    for policy_name, integrated_feats, retrieval_key in [
        ("GraphBridge", integrated_features_graphbridge, "GARDEN-GraphBridge"),
        ("Random", integrated_features_random, "Random"),
        ("Semantic", integrated_features_semantic, "Semantic"),
    ]:
        integrated_garden_scores = garden_score_fn(augment_fever_boundary_contrast(integrated_feats))
        int_rows.extend(
            integration_rows(
                candidate_rows,
                test_indices,
                memory_pools,
                retrievals,
                retrieval_key,
                args.evidence_top_k,
                method_scores["GARDEN"],
                integrated_garden_scores,
            )
        )
    for row in det_rows:
        print(row, flush=True)
    for row in ret_rows:
        print(row, flush=True)
    for row in int_rows:
        print(row, flush=True)
    for row in unc_rows:
        print(row, flush=True)
    interval_rows = acquisition_interval_rows(ret_rows, int_rows, args.evidence_top_k)
    budget_rows, paired_rows = acquisition_budget_rows(
        candidate_rows,
        test_indices,
        memory_pools,
        retrievals,
        args.evidence_top_k,
    )
    for row in paired_rows:
        print(row, flush=True)

    print("[6/7] Writing results results and config", flush=True)
    suffix = (
        f"fever_external_acquisition_seed{args.seed}_mem{args.memory_page_budget}_"
        f"page{args.page_budget}_sent{args.evidence_top_k}_"
        f"{'full' if args.limit_dev_claims is None else 'limit' + str(args.limit_dev_claims)}"
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUT_DIR / f"{suffix}_detection_results.csv", det_rows)
    write_csv(OUT_DIR / f"{suffix}_uncertainty_results.csv", unc_rows)
    write_csv(OUT_DIR / f"{suffix}_uncertainty_triage_results.csv", triage_rows)
    write_csv(OUT_DIR / f"{suffix}_retrieval_results.csv", ret_rows)
    write_csv(OUT_DIR / f"{suffix}_integration_results.csv", int_rows)
    write_csv(OUT_DIR / f"{suffix}_acquisition_wilson_intervals.csv", interval_rows)
    write_csv(OUT_DIR / f"{suffix}_acquisition_budget_results.csv", budget_rows)
    write_csv(OUT_DIR / f"{suffix}_acquisition_paired_tests.csv", paired_rows)
    if args.promote:
        write_csv(OUT_DIR / "fever_external_acquisition_detection_results.csv", det_rows)
        write_csv(OUT_DIR / "fever_external_acquisition_uncertainty_results.csv", unc_rows)
        write_csv(OUT_DIR / "fever_uncertainty_triage_results.csv", triage_rows)
        write_csv(OUT_DIR / "fever_external_acquisition_retrieval_results.csv", ret_rows)
        write_csv(OUT_DIR / "fever_external_acquisition_integration_results.csv", int_rows)
        write_csv(OUT_DIR / "fever_acquisition_wilson_intervals.csv", interval_rows)
        write_csv(OUT_DIR / "fever_acquisition_budget_results.csv", budget_rows)
        write_csv(OUT_DIR / "fever_acquisition_paired_tests.csv", paired_rows)
    incremental_methods = {
        "GARDEN": method_scores["GARDEN"],
        "TRACE-AKA": method_scores["TRACE-AKA"],
    }
    incremental_val_scores = {
        name: np.asarray(scores, dtype=np.float32)[val_sorted]
        for name, scores in incremental_methods.items()
    }
    incremental_skipped_reason = None
    test_sorted = sorted(test_indices)
    if len(set(np.asarray(labels, dtype=np.int64)[test_sorted].tolist())) < 2:
        incremental_skipped_reason = "test split has only one class"
        if args.promote:
            raise ValueError("Promoted FEVER incremental simulation requires both ID and OOD test labels.")
        print(f"[FEVER] Skipping incremental simulation: {incremental_skipped_reason}", flush=True)
        inc_rows = []
    else:
        inc_rows = incremental_ood_simulation(
            incremental_methods, labels, test_indices,
            validation_scores=incremental_val_scores,
            validation_labels=labels[val_sorted],
            batch_size=max(50, len(test_indices) // 20), max_window=1000,
        )
        write_csv(OUT_DIR / f"{suffix}_incremental_results.csv", inc_rows)
        write_csv(OUT_DIR / "fever_external_acquisition_incremental_results.csv", inc_rows)
    if args.write_pair_scores:
        write_csv(OUT_DIR / f"{suffix}_claim_scores.csv", pair_rows)

    config = vars(args).copy()
    config.update(
        {
            "train_claims_with_evidence": len(train_claims),
            "dev_claims_with_evidence": len(dev_claims),
            "memory_pages": len(memory_pages),
            "label_counts": dict(label_counts),
            "feature_names": FEATURE_NAMES,
            "garden_feature_names": FEATURE_NAMES + fever_boundary_contrast_feature_names(),
            "semantic_feature_indices": SEMANTIC_INDICES,
            "external_only_feature_indices": EXTERNAL_ONLY_INDICES,
            "gain_only_feature_indices": GAIN_ONLY_INDICES,
            "lexical_gain_feature_indices": LEXICAL_GAIN_INDICES,
            "trace_coherence_gain_feature_indices": TRACE_COHERENCE_GAIN_INDICES,
            "page_gain_feature_indices": PAGE_GAIN_INDICES,
            "trace_aka_feature_indices": TRACE_AKA_INDICES,
            "trace_aka_no_structure_feature_indices": TRACE_NO_STRUCTURE_INDICES,
            "mahalanobis_feature_indices": SEMANTIC_INDICES,
            "mc_dropout_feature_indices": garden_selection["feature_indices"],
            "garden_boundary_contrast_feature_indices": boundary_contrast_indices,
            "garden_evidence_union_semantic_head_indices": None,
            "garden_evidence_union_boundary_head_indices": None,
            "garden_evidence_union_external_head_indices": None,
            "garden_evidence_margin_specs": None,
            "garden_selector": garden_selection["key"],
            "garden_selector_label": garden_selection["label"],
            "garden_selection_margin": selection_margin,
            "garden_selected_feature_indices": garden_selection["feature_indices"],
            "garden_candidate_metrics": garden_candidate_metrics,
            "incremental_skipped_reason": incremental_skipped_reason,
            "mc_dropout_hidden": args.mc_dropout_hidden,
            "mc_dropout_p": args.mc_dropout_p,
            "mc_dropout_epochs": args.mc_dropout_epochs,
            "mc_dropout_lr": args.mc_dropout_lr,
            "mc_dropout_samples": args.mc_dropout_samples,
            "candidate_cache": str(candidate_cache_paths(args)[0].relative_to(ROOT)),
            "selected_page_cache": str(page_path.relative_to(ROOT)),
            "method_budget_note": (
                "All FEVER detectors use the same dev claims, train-derived current memory pages, "
                "full-Wikipedia title index, page budget, sentence budget, validation split, "
                "StandardScaler, and balanced logistic-regression calibrator. TRACE-AKA differs "
                "from TRACE-semantic by exposing external evidence coherence and page-hierarchy "
                "features, not by increasing the retrieval budget. The GraphBridge retrieval "
                "variant uses the same external pages and sentence pool, then reranks sentences "
                "with boundary-node overlap, page-cluster bridge strength, and sentence-position "
                "priors. BM25-Sentence is a standard Okapi BM25 reranker over the identical "
                "external sentence pool. The integration audit inserts only the retrieved "
                "GraphBridge evidence sentences into the current memory pool and recomputes "
                "GARDEN scores; gold evidence is used only for post-hoc coverage measurement."
            ),
            "runtime_sec": time.time() - start,
        }
    )
    config_path = OUT_DIR / f"{suffix}_config.json"
    write_text_replace(config_path, json.dumps(config, indent=2))
    write_text_replace(OUT_DIR / "fever_external_acquisition_config.json", json.dumps(config, indent=2))
    if args.promote:
        if args.limit_dev_claims is not None:
            raise ValueError("--promote is only allowed for full FEVER runs without --limit-dev-claims.")
        write_csv(TEX_DATA / "fever_external_acquisition_detection_results.csv", det_rows)
        write_csv(TEX_DATA / "fever_external_acquisition_uncertainty_results.csv", unc_rows)
        write_csv(TEX_DATA / "fever_uncertainty_triage_results.csv", triage_rows)
        write_csv(TEX_DATA / "fever_external_acquisition_retrieval_results.csv", ret_rows)
        write_csv(TEX_DATA / "fever_external_acquisition_integration_results.csv", int_rows)
        write_csv(TEX_DATA / "fever_acquisition_wilson_intervals.csv", interval_rows)
        write_csv(TEX_DATA / "fever_acquisition_budget_results.csv", budget_rows)
        write_csv(TEX_DATA / "fever_acquisition_paired_tests.csv", paired_rows)
        write_csv(TEX_DATA / "fever_external_acquisition_incremental_results.csv", inc_rows)
        write_text_replace(TEX_DATA / "fever_external_acquisition_config.json", json.dumps(config, indent=2))

    print("[7/7] Done", flush=True)
    print(f"runtime_sec={config['runtime_sec']:.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit-dev-claims", type=int, default=None)
    parser.add_argument("--memory-page-budget", type=int, default=10000)
    parser.add_argument("--page-budget", type=int, default=50)
    parser.add_argument("--sentence-pool", type=int, default=40)
    parser.add_argument("--evidence-top-k", type=int, default=5)
    parser.add_argument("--max-title-df", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--val-ratio", type=float, default=0.7)
    parser.add_argument("--mc-dropout-hidden", type=int, default=32)
    parser.add_argument("--mc-dropout-p", type=float, default=0.2)
    parser.add_argument("--mc-dropout-epochs", type=int, default=120)
    parser.add_argument("--mc-dropout-lr", type=float, default=0.003)
    parser.add_argument("--mc-dropout-samples", type=int, default=30)
    parser.add_argument("--rebuild-title-index", action="store_true")
    parser.add_argument("--rebuild-candidates", action="store_true")
    parser.add_argument("--write-pair-scores", action="store_true")
    parser.add_argument("--promote", action="store_true")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
