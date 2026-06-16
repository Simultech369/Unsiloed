import math
import re
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Set, Tuple


_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "this",
    "to",
    "was",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}

_NEGATION_MARKERS = {
    "avoid",
    "excluding",
    "except",
    "exclude",
    "minus",
    "never",
    "no",
    "not",
    "without",
}

_SUBQUERY_SPLIT_RE = re.compile(r"\b(?:and|then|after|while|plus)\b|[,;]")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def agentic_retrieve(
    chunks: Sequence[Dict],
    query: str,
    top_k: int = 5,
    max_hops: int = 2,
) -> Dict:
    """
    Rank document chunks for multi-hop and negation-heavy queries.

    The algorithm keeps the implementation dependency-free on purpose:
    1. break the query into subqueries,
    2. score each chunk lexically with lightweight IDF weighting,
    3. greedily select chunks that cover new subqueries while avoiding
       chunks that strongly match negated terms.
    """
    if not query or not query.strip():
        raise ValueError("query is required")
    if not chunks:
        return {
            "query": query,
            "top_k": top_k,
            "max_hops": max_hops,
            "subqueries": [],
            "results": [],
        }

    prepared_chunks = [_prepare_chunk(chunk, index) for index, chunk in enumerate(chunks)]
    corpus = [entry["tokens"] for entry in prepared_chunks]
    idf = _compute_idf(corpus)
    query_plan = _build_query_plan(query)

    ranked = _rank_chunks(prepared_chunks, query_plan, idf, top_k=top_k, max_hops=max_hops)
    return {
        "query": query,
        "top_k": top_k,
        "max_hops": max_hops,
        "subqueries": [
            {
                "text": subquery["text"],
                "required_terms": sorted(subquery["required_terms"]),
                "negated_terms": sorted(subquery["negated_terms"]),
            }
            for subquery in query_plan["subqueries"]
        ],
        "results": ranked,
    }


def _prepare_chunk(chunk: Dict, index: int) -> Dict:
    text = chunk.get("text", "") if isinstance(chunk, dict) else str(chunk)
    metadata = chunk.get("metadata", {}) if isinstance(chunk, dict) else {}
    tokens = _tokenize(text)
    token_counts = Counter(tokens)
    return {
        "index": index,
        "text": text,
        "metadata": metadata,
        "tokens": set(tokens),
        "token_counts": token_counts,
        "source": chunk,
    }


def _build_query_plan(query: str) -> Dict:
    subqueries = []
    for raw_subquery in _split_subqueries(query):
        tokens = _tokenize(raw_subquery)
        negated_terms = _extract_negated_terms(tokens)
        required_terms = {
            token
            for token in tokens
            if token not in _STOPWORDS and token not in _NEGATION_MARKERS and token not in negated_terms
        }
        if required_terms or negated_terms:
            subqueries.append(
                {
                    "text": raw_subquery.strip(),
                    "required_terms": required_terms,
                    "negated_terms": negated_terms,
                }
            )

    if not subqueries:
        fallback_terms = {token for token in _tokenize(query) if token not in _STOPWORDS}
        subqueries.append(
            {
                "text": query.strip(),
                "required_terms": fallback_terms,
                "negated_terms": set(),
            }
        )

    return {"subqueries": subqueries}


def _split_subqueries(query: str) -> List[str]:
    parts = [part.strip() for part in _SUBQUERY_SPLIT_RE.split(query) if part.strip()]
    return parts or [query]


def _extract_negated_terms(tokens: Sequence[str]) -> Set[str]:
    negated_terms = set()
    for index, token in enumerate(tokens):
        if token in _NEGATION_MARKERS:
            for lookahead in tokens[index + 1 : index + 4]:
                if lookahead in _STOPWORDS or lookahead in _NEGATION_MARKERS:
                    continue
                negated_terms.add(lookahead)
    return negated_terms


def _compute_idf(corpus: Sequence[Set[str]]) -> Dict[str, float]:
    total_docs = len(corpus)
    doc_frequency = Counter()
    for tokens in corpus:
        doc_frequency.update(tokens)
    return {
        token: math.log((1 + total_docs) / (1 + frequency)) + 1.0
        for token, frequency in doc_frequency.items()
    }


def _rank_chunks(
    prepared_chunks: Sequence[Dict],
    query_plan: Dict,
    idf: Dict[str, float],
    top_k: int,
    max_hops: int,
) -> List[Dict]:
    selected = []
    covered_subqueries: Set[int] = set()
    remaining = list(prepared_chunks)
    hop_budget = max(1, max_hops)

    while remaining and len(selected) < top_k and hop_budget > 0:
        scored = []
        for chunk in remaining:
            score, explanation = _score_chunk(chunk, query_plan["subqueries"], idf, covered_subqueries)
            scored.append((score, explanation, chunk))

        scored.sort(key=lambda item: (item[0], -item[2]["index"]), reverse=True)
        best_score, explanation, best_chunk = scored[0]
        if best_score <= 0:
            break

        result = {
            "rank": len(selected) + 1,
            "score": round(best_score, 4),
            "text": best_chunk["text"],
            "metadata": best_chunk["metadata"],
            "matched_terms": explanation["matched_terms"],
            "covered_subqueries": explanation["covered_subqueries"],
            "negated_terms_hit": explanation["negated_terms_hit"],
        }
        selected.append(result)
        covered_subqueries.update(explanation["covered_subqueries"])
        remaining = [chunk for chunk in remaining if chunk["index"] != best_chunk["index"]]
        hop_budget -= 1 if explanation["covered_subqueries"] else 0

    if len(selected) < top_k:
        leftovers = []
        for chunk in remaining:
            score, explanation = _score_chunk(chunk, query_plan["subqueries"], idf, covered_subqueries)
            if score <= 0:
                continue
            leftovers.append((score, explanation, chunk))
        leftovers.sort(key=lambda item: item[0], reverse=True)
        for score, explanation, chunk in leftovers[: top_k - len(selected)]:
            selected.append(
                {
                    "rank": len(selected) + 1,
                    "score": round(score, 4),
                    "text": chunk["text"],
                    "metadata": chunk["metadata"],
                    "matched_terms": explanation["matched_terms"],
                    "covered_subqueries": explanation["covered_subqueries"],
                    "negated_terms_hit": explanation["negated_terms_hit"],
                }
            )

    return selected


def _score_chunk(
    chunk: Dict,
    subqueries: Sequence[Dict],
    idf: Dict[str, float],
    covered_subqueries: Set[int],
) -> Tuple[float, Dict]:
    score = 0.0
    matched_terms: Set[str] = set()
    covered_now: List[int] = []
    negated_terms_hit: Set[str] = set()

    for index, subquery in enumerate(subqueries):
        required = subquery["required_terms"]
        negated = subquery["negated_terms"]
        matches = required & chunk["tokens"]
        negation_hits = negated & chunk["tokens"]

        term_score = sum(idf.get(term, 1.0) * min(chunk["token_counts"][term], 2) for term in matches)
        negation_penalty = sum(idf.get(term, 1.0) * 2.5 for term in negation_hits)

        if matches:
            score += term_score
            matched_terms.update(matches)
            if index not in covered_subqueries:
                score += 2.0
                covered_now.append(index)
            else:
                score += 0.5

        if len(matches) >= 2:
            score += 0.75

        if negation_hits:
            score -= negation_penalty
            negated_terms_hit.update(negation_hits)

    if covered_now:
        score += 0.5 * len(covered_now)

    if matched_terms and not negated_terms_hit:
        score += 0.5

    return score, {
        "matched_terms": sorted(matched_terms),
        "covered_subqueries": covered_now,
        "negated_terms_hit": sorted(negated_terms_hit),
    }


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())
