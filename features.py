"""Within-pool retrieval and the 22 features of the conditional logit ranker."""

import hashlib
import math
import re
import unicodedata
from collections import Counter
from itertools import combinations, pairwise

import numpy as np

STOP = frozenset(
    "a an the and or of for to by in on from into at as with is are was were be been "
    "being do does did has have had can could would will should this these that those "
    "it its his her their he she they them him you i we our your what which who when "
    "where whom how why whose there than so if also".split()
)

FEATURE_NAMES = [
    "bm25",
    "cosine",
    "term_coverage",
    "bigram_coverage",
    "title_coverage",
    "title_fraction",
    "title_mention",
    "full_title",
    "union",
    "min_unique",
    "union_bigram",
    "title_union",
    "min_title_unique",
    "distinct_names",
    "link",
    "reciprocal",
    "discounted_link",
    "anchored_link",
    "relevant_source",
    "unambiguous_names",
    "new_target_terms",
    "duplicate_title",
]


def tokens(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


def terms(text):
    return [word for word in tokens(text) if word not in STOP]


def short_title(title):
    base = re.sub(r"\s*\([^()]*\)\s*$", "", title).strip()
    return tokens(base) or tokens(title)


def bigrams(words):
    return set(pairwise(words))


def phrase(words):
    return " " + " ".join(words) + " "


class Pool:
    """Use the original document indices throughout, including after BM25 sorting."""

    def __init__(self, question, docs):
        if len(docs) < 2:
            raise ValueError("A question needs at least two candidate passages.")
        self.question = question
        self.docs = docs
        self.n = len(docs)
        self.keys = [
            hashlib.sha256(f"{title}\n{body}".encode()).hexdigest() for title, body in docs
        ]
        self.query = terms(question)
        self.words = [terms(f"{title} {body}") for title, body in docs]
        self.tf = [Counter(words) for words in self.words]
        self.df = Counter(word for counts in self.tf for word in counts)
        self.bm25 = self._bm25()
        self.order = sorted(range(self.n), key=lambda i: (-self.bm25[i], self.keys[i]))

    def _bm25(self, k1=0.9, b=0.4):
        avg = sum(map(len, self.words)) / self.n or 1.0
        idf = {t: math.log1p((self.n - self.df[t] + 0.5) / (self.df[t] + 0.5)) for t in self.query}
        scores = []
        for counts, words in zip(self.tf, self.words, strict=True):
            norm = k1 * (1 - b + b * len(words) / avg)
            scores.append(
                sum(
                    w * (k1 + 1) * counts[t] / (counts[t] + norm)
                    for t, w in idf.items()
                    if counts[t]
                )
            )
        return scores

    def idf(self, word):
        return 1 + math.log((1 + self.n) / (1 + self.df[word]))

    def _vector(self, counts):
        v = {t: n * self.idf(t) for t, n in counts.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    def cosines(self):
        query = self._vector(Counter(self.query))
        for counts in self.tf:
            doc = self._vector(counts)
            yield sum(w * doc.get(t, 0.0) for t, w in query.items())


def pair_features(pool):
    """Return unordered index pairs and their feature matrix in the same order."""
    n = pool.n
    q = tokens(pool.question)
    query = set(pool.query) or set(q)
    weights = {t: pool.idf(t) for t in sorted(query)}
    total = sum(weights.values()) or 1.0
    weights = {t: w / total for t, w in weights.items()}

    def coverage(words):
        return sum(weights[t] for t in sorted(words))

    # Exact title phrases and bigrams keep stop words.
    names = [short_title(t) for t, _ in pool.docs]
    full = [tokens(t) for t, _ in pool.docs]
    bodies = [tokens(b) for _, b in pool.docs]
    question = phrase(q)
    named = [int(bool(t) and phrase(t) in question) for t in names]
    title_terms = [set(terms(" ".join(t))) or set(t) for t in names]
    titles = [query & t for t in title_terms]
    hits = [query & set(words) for words in pool.words]
    qb = bigrams(q)
    grams = [qb & (bigrams(t) | bigrams(b)) for t, b in zip(full, bodies, strict=True)]
    denom = max(1, len(qb))
    peak = max(pool.bm25) or 1.0
    single = np.array(
        [
            [
                pool.bm25[i] / peak,
                cosine,
                coverage(hits[i]),
                len(grams[i]) / denom,
                coverage(titles[i]),
                len(titles[i]) / max(1, len(title_terms[i])),
                named[i],
                int(bool(full[i]) and phrase(full[i]) in question),
            ]
            for i, cosine in enumerate(pool.cosines())
        ],
        dtype=np.float64,
    )

    # A directed edge i -> j means the body of i contains the short title of j.
    text = [phrase(b) for b in bodies]
    edge = [
        [int(i != j and bool(t) and phrase(t) in text[i]) for j, t in enumerate(names)]
        for i in range(n)
    ]
    incoming = list(map(sum, zip(*edge, strict=True)))
    outgoing = list(map(sum, edge))
    counts = Counter(map(tuple, names))
    copies = [counts[tuple(t)] for t in names]
    anchors = [named[i] / math.sqrt(copies[i]) for i in range(n)]

    def link(i, j):
        if not edge[i][j]:
            return 0.0
        return 1 / math.sqrt(outgoing[i] * incoming[j] * copies[j])

    def joint(i, j):
        left, right = coverage(hits[i] - hits[j]), coverage(hits[j] - hits[i])
        ti, tj = titles[i] - titles[j], titles[j] - titles[i]
        distinct = int(bool(ti and tj))
        a, b = link(i, j), link(j, i)
        return [
            coverage(hits[i] | hits[j]),
            min(left, right),
            len(grams[i] | grams[j]) / denom,
            coverage(titles[i] | titles[j]),
            min(coverage(ti), coverage(tj)),
            named[i] * named[j] * distinct,
            max(edge[i][j], edge[j][i]),
            min(edge[i][j], edge[j][i]),
            max(a, b),
            max(a * anchors[i], b * anchors[j]),
            max(a * single[i, 0], b * single[j, 0]),
            anchors[i] * anchors[j] * distinct,
            max(a * right, b * left),
            int(names[i] == names[j]),
        ]

    pairs = list(combinations(range(n), 2))
    first, second = np.asarray(pairs).T
    matrix = np.column_stack((single[first] + single[second], [joint(*p) for p in pairs]))
    return pairs, matrix
