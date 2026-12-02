"""Deterministic passage relevance for the Researcher (no LLM; SRS tool permissions).

BM25 over the passages of one document, with the sub-task question and its search queries as the
query. Passage text is untrusted data: it is only tokenized and counted, never interpreted.
"""

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence

from app.schemas.evidence import PassageIn
from app.schemas.plan import SubTask

K1 = 1.5
B = 0.75

# Words, numbers with decimal/thousand separators and number+unit tokens ("3.3v", "42", "esp32").
_TOKEN = re.compile(r"[^\W_]+(?:[.,]\d+[^\W_]*)*")

STOPWORDS = frozenset(
    {
        # English
        "a", "about", "after", "all", "also", "an", "and", "any", "are", "as", "at", "be",
        "been", "between", "but", "by", "can", "do", "does", "for", "from", "has", "have",
        "how", "if", "in", "into", "is", "it", "its", "more", "most", "not", "of", "on", "or",
        "other", "should", "so", "than", "that", "the", "their", "them", "then", "there",
        "these", "they", "this", "those", "to", "under", "up", "use", "used", "using", "vs",
        "was", "were", "what", "when", "where", "which", "while", "who", "why", "will", "with",
        "would", "you", "your",
        # Turkish
        "acaba", "ama", "ancak", "bir", "biri", "bu", "da", "daha", "de", "en", "gibi", "hangi",
        "hem", "her", "ile", "için", "ise", "kadar", "ki", "mi", "m\u0131", "mu", "mü",
        "nas\u0131l", "ne", "neden", "nedir", "olan", "olarak", "ve", "veya", "ya", "yani",
        "çok", "şu",
    }
)  # fmt: skip


def tokenize(text: str) -> list[str]:
    """Lower-cased unicode word tokens without stopwords. Tokens containing a digit are always
    kept (numbers and units matter for technical questions); other one-letter tokens are not."""
    lowered = text.lower().replace("\u0307", "")  # "İ".lower() leaves a combining dot
    out: list[str] = []
    for tok in _TOKEN.findall(lowered):
        has_digit = any(ch.isdigit() for ch in tok)
        if has_digit or (len(tok) > 1 and tok not in STOPWORDS):
            out.append(tok)
    return out


def query_terms(task: SubTask) -> list[str]:
    """Unique query terms from the sub-task question and its search queries, in order."""
    seen: dict[str, None] = {}
    for text in (task.question, *task.search_queries):
        for tok in tokenize(text):
            seen.setdefault(tok, None)
    return list(seen)


def bm25_scores(documents: Sequence[Sequence[str]], terms: Iterable[str]) -> list[float]:
    """BM25 score of every tokenized document against `terms` (corpus = `documents`)."""
    n = len(documents)
    if n == 0:
        return []
    unique_terms = list(dict.fromkeys(terms))
    counts = [Counter(doc) for doc in documents]
    avg_len = sum(len(doc) for doc in documents) / n or 1.0
    df = {t: sum(1 for c in counts if t in c) for t in unique_terms}
    scores: list[float] = []
    for doc, tf in zip(documents, counts, strict=True):
        norm = K1 * (1 - B + B * len(doc) / avg_len)
        score = 0.0
        for t in unique_terms:
            f = tf.get(t, 0)
            if f == 0:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            score += idf * f * (K1 + 1) / (f + norm)
        scores.append(score)
    return scores


def select_passages(passages: Sequence[PassageIn], task: SubTask, k: int) -> list[PassageIn]:
    """Top `k` passages with a positive score, best first; ties keep document order.

    Returns an empty list when no passage shares a term with the task."""
    if k <= 0 or not passages:
        return []
    terms = query_terms(task)
    if not terms:
        return []
    scores = bm25_scores([tokenize(p.text) for p in passages], terms)
    ranked = sorted(
        (i for i, s in enumerate(scores) if s > 0),
        key=lambda i: (-scores[i], i),
    )
    return [passages[i] for i in ranked[:k]]
