"""Bilingual RAG retrieval ablation benchmark (Recall@1, Recall@3, MRR, NDCG@3).

Compares 5 real retrieval strategies on the exact same `KnowledgeEngine` corpus:
1. `bm25_only`        — Okapi BM25 lexical scoring
2. `tfidf_only`       — TF-IDF cosine similarity
3. `weighted_hybrid`  — max-normalized 0.55*BM25 + 0.45*TF-IDF
4. `rrf_hybrid`       — Reciprocal Rank Fusion (k=60) over BM25 & TF-IDF rankings
5. `hybrid_kg_expand` — RRF hybrid with 1-hop SQLite Knowledge Graph entity expansion
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .knowledge import Chunk, HybridRAGIndex, KnowledgeEngine, _EN_STOPWORDS, tokenize_bilingual_rag

_EN_TERM_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_+-]*")
_ZH_TERM_RE = re.compile(r"[\u4e00-\u9fff]{2,}")

STRATEGIES: tuple[str, ...] = (
    "bm25_only",
    "tfidf_only",
    "weighted_hybrid",
    "rrf_hybrid",
    "hybrid_kg_expand",
)


def _score_all(index: HybridRAGIndex, query: str) -> tuple[list[float], list[float]]:
    n = len(index.chunks)
    if n == 0 or not query.strip():
        return [], []
    q_tokens = tokenize_bilingual_rag(query)
    if not q_tokens:
        return [0.0] * n, [0.0] * n
    q_tf = Counter(q_tokens)
    q_vec = {
        t: (1.0 + math.log(c)) * index._idf_tfidf[t]
        for t, c in q_tf.items()
        if t in index._idf_tfidf
    }
    q_norm = math.sqrt(sum(w * w for w in q_vec.values()))

    bm25_scores: list[float] = []
    tfidf_scores: list[float] = []
    for idx in range(n):
        bm25 = 0.0
        if index._avgdl:
            tf = index._doc_tf[idx]
            norm_f = index.k1 * (1.0 - index.b + index.b * (index._doc_len[idx] / index._avgdl))
            for t, qf in q_tf.items():
                f = tf.get(t, 0)
                if f:
                    bm25 += index._idf_bm25.get(t, 0.0) * ((f * (index.k1 + 1.0)) / (f + norm_f)) * (1.0 + 0.1 * (qf - 1))
        d_norm = index._tfidf_norms[idx]
        tfidf = (
            sum(w * index._tfidf_vecs[idx].get(t, 0.0) for t, w in q_vec.items()) / (q_norm * d_norm)
            if (q_norm and d_norm)
            else 0.0
        )
        bm25_scores.append(bm25)
        tfidf_scores.append(tfidf)
    return bm25_scores, tfidf_scores


def _rank_indices(scores: list[float]) -> list[int]:
    return [i for i in sorted(range(len(scores)), key=lambda i: scores[i], reverse=True) if scores[i] > 0.0]


def _expand_query_with_kg(knowledge: KnowledgeEngine, query: str, max_terms: int = 4) -> str:
    seed_terms = [t for t in _EN_TERM_RE.findall(query) if len(t) >= 3 and t.lower() not in _EN_STOPWORDS]
    seed_terms += [r for r in _ZH_TERM_RE.findall(query) if len(r) >= 2]
    if not seed_terms:
        return query
    triples = knowledge.db.list_triples(search_terms=seed_terms[:6], limit=10)
    extra: list[str] = []
    lower_q = query.lower()
    seen: set[str] = set()
    for t in triples:
        for ent in (str(t["subject"]), str(t["object"])):
            low = ent.lower()
            if low in lower_q or low in seen or len(ent) < 2:
                continue
            seen.add(low)
            extra.append(ent)
            if len(extra) >= max_terms:
                break
        if len(extra) >= max_terms:
            break
    return (query + " " + " ".join(extra)).strip() if extra else query


def retrieve_with_strategy(
    knowledge: KnowledgeEngine,
    query: str,
    strategy: str,
    *,
    top_k: int = 3,
    rrf_k: int = 60,
    bm25_weight: float = 0.55,
) -> list[Chunk]:
    idx = knowledge.rag
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy!r}; expected one of {STRATEGIES}")

    effective_query = _expand_query_with_kg(knowledge, query) if strategy == "hybrid_kg_expand" else query
    bm25_s, tfidf_s = _score_all(idx, effective_query)
    if not bm25_s:
        return []

    if strategy == "bm25_only":
        ranked = _rank_indices(bm25_s)[:top_k]
        return [idx.chunks[i] for i in ranked]
    if strategy == "tfidf_only":
        ranked = _rank_indices(tfidf_s)[:top_k]
        return [idx.chunks[i] for i in ranked]
    if strategy == "weighted_hybrid":
        max_b = max(bm25_s) or 1.0
        max_t = max(tfidf_s) or 1.0
        tw = 1.0 - bm25_weight
        fused = [
            bm25_weight * (b / max_b) + tw * (t / max_t) if (b > 0 or t > 0) else 0.0
            for b, t in zip(bm25_s, tfidf_s)
        ]
        return [idx.chunks[i] for i in _rank_indices(fused)[:top_k]]

    # rrf_hybrid or hybrid_kg_expand
    b_rank = _rank_indices(bm25_s)
    t_rank = _rank_indices(tfidf_s)
    rrf: dict[int, float] = {}
    for pos, doc_i in enumerate(b_rank, start=1):
        rrf[doc_i] = rrf.get(doc_i, 0.0) + 1.0 / (rrf_k + pos)
    for pos, doc_i in enumerate(t_rank, start=1):
        rrf[doc_i] = rrf.get(doc_i, 0.0) + 1.0 / (rrf_k + pos)
    top_ids = sorted(rrf.keys(), key=lambda i: (rrf[i], bm25_s[i], tfidf_s[i]), reverse=True)[:top_k]
    return [idx.chunks[i] for i in top_ids]


def _is_relevant(chunk: Chunk, case: dict[str, Any]) -> bool:
    if chunk.source != case["expected_source"]:
        return False
    hint = str(case.get("expected_section_hint", "")).strip().lower()
    keywords = [str(k).lower() for k in case.get("expected_keywords", [])]
    hay = f"{chunk.title} {chunk.section} {chunk.text}".lower()
    if hint and hint in f"{chunk.title} {chunk.section}".lower():
        return True
    if keywords and any(kw in hay for kw in keywords):
        return True
    return not hint and not keywords


def run_rag_benchmark(
    knowledge: KnowledgeEngine,
    gold_path: str | Path,
    *,
    top_k: int = 3,
    ensure_sample_docs: bool = True,
) -> dict[str, Any]:
    """Run reproducible bilingual ablation benchmark over `gold_path`."""
    gold_file = Path(gold_path)
    cases: list[dict[str, Any]] = json.loads(gold_file.read_text(encoding="utf-8"))

    if ensure_sample_docs:
        data_dir = gold_file.parent
        existing_sources = {c.source for c in knowledge.rag.chunks}
        pol_dir = data_dir / "policies"
        if pol_dir.is_dir() and not any(s.endswith(".md") for s in existing_sources):
            knowledge.seed_policies_dir(pol_dir)
        for sample_name, vtag in (("sample_doc_v2.txt", "v2"), ("sample_knowledge.pdf", "pdf-v1")):
            if sample_name not in existing_sources:
                spath = data_dir / "samples" / sample_name
                if spath.is_file():
                    knowledge.ingest_file(spath, version_tag=vtag, extract_kg=True, index_rag=True)

    results_by_strategy: list[dict[str, Any]] = []
    for strat in STRATEGIES:
        r1 = 0
        r3 = 0
        mrr_sum = 0.0
        ndcg_sum = 0.0
        zh_r3 = 0
        zh_n = 0
        en_r3 = 0
        en_n = 0

        for case in cases:
            hits = retrieve_with_strategy(knowledge, str(case["query"]), strat, top_k=top_k)
            rels = [1 if _is_relevant(ch, case) else 0 for ch in hits]
            hit1 = 1 if (rels and rels[0] == 1) else 0
            hit3 = 1 if any(rels[:top_k]) else 0
            r1 += hit1
            r3 += hit3
            rr = next((1.0 / (i + 1) for i, rv in enumerate(rels) if rv == 1), 0.0)
            mrr_sum += rr
            dcg = sum(rv / math.log2(i + 2) for i, rv in enumerate(rels[:top_k]))
            total_rel = sum(1 for ch in knowledge.rag.chunks if _is_relevant(ch, case))
            ideal_k = min(top_k, max(1, total_rel))
            idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_k))
            ndcg_sum += (dcg / idcg) if idcg > 0 else 0.0

            if case.get("lang") == "en":
                en_n += 1
                en_r3 += hit3
            else:
                zh_n += 1
                zh_r3 += hit3

        n = max(1, len(cases))
        results_by_strategy.append(
            {
                "strategy": strat,
                "queries": len(cases),
                "recall_at_1": round(r1 / n, 4),
                "recall_at_3": round(r3 / n, 4),
                "mrr": round(mrr_sum / n, 4),
                "ndcg_at_3": round(ndcg_sum / n, 4),
                "zh_recall_at_3": round(zh_r3 / max(1, zh_n), 4),
                "en_recall_at_3": round(en_r3 / max(1, en_n), 4),
            }
        )

    best = max(results_by_strategy, key=lambda r: (r["mrr"], r["ndcg_at_3"], r["recall_at_1"]))
    md_lines = [
        "# Bilingual RAG Retrieval Ablation Benchmark",
        "",
        f"- Gold queries: `{len(cases)}` · Indexed chunks: `{knowledge.rag.stats()['chunk_count']}` · KG triples: `{len(knowledge.db.list_triples(limit=1000))}`",
        "",
        "| Strategy | Recall@1 | Recall@3 | MRR | NDCG@3 | ZH R@3 | EN R@3 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results_by_strategy:
        md_lines.append(
            f"| `{row['strategy']}` | {row['recall_at_1']:.4f} | {row['recall_at_3']:.4f} "
            f"| {row['mrr']:.4f} | {row['ndcg_at_3']:.4f} | {row['zh_recall_at_3']:.4f} | {row['en_recall_at_3']:.4f} |"
        )
    return {
        "queries": len(cases),
        "chunks_indexed": knowledge.rag.stats()["chunk_count"],
        "kg_triples": len(knowledge.db.list_triples(limit=1000)),
        "best_strategy": best["strategy"],
        "strategies": results_by_strategy,
        "markdown": "\n".join(md_lines) + "\n",
    }
