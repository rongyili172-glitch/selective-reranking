"""Pair scoring, confidence gating and the three prompts in Appendix A."""

import json
import re
from pathlib import Path

import numpy as np

from features import FEATURE_NAMES, Pool, pair_features

CONFIG = Path(__file__).resolve().parent / "configs"
INFERENCE = json.loads((CONFIG / "inference.json").read_text(encoding="utf-8"))


def load_weights(path=CONFIG / "pair_logit.json"):
    model = json.loads(path.read_text(encoding="utf-8"))
    weights = np.asarray(model["weights"], dtype=np.float64)
    if model["features"] != FEATURE_NAMES or weights.shape != (len(FEATURE_NAMES),):
        raise ValueError("Expected the 22 Pair logit features in training order.")
    if not np.isfinite(weights).all():
        raise ValueError("Weights must be finite.")
    return weights


def initial_pair(pool: Pool, weights):
    """Return the winning pair and its probability among all unordered pairs."""
    pairs, matrix = pair_features(pool)
    scores = matrix @ weights
    best = min(
        range(len(pairs)),
        key=lambda k: (-scores[k], sorted(pool.keys[i] for i in pairs[k])),
    )
    confidence = 1.0 / np.exp(scores - scores[best]).sum()
    return pairs[best], float(confidence)


def evidence(pool, order):
    return "\n\n".join(
        f"[{rank}] {pool.docs[i][0]}\n{pool.docs[i][1]}" for rank, i in enumerate(order, 1)
    )


def selection_prompt(pool, mode):
    question = f"Question: {pool.question}"
    head = f"{question}\n\n{evidence(pool, pool.order)}\n\n{question}\n"
    if mode == "set":
        return head + (
            "Select exactly 2 passages that together cover the information needed "
            "to answer the question. Choose complementary passages when necessary. "
            "Return only their identifiers in brackets, for example [2] [1]."
        )
    if mode == "list":
        return head + (
            f"Rank the {pool.n} passages by relevance to the question, most relevant first. "
            "Give only the first 2 identifiers in descending order of relevance, "
            "in the form [2] > [1]."
        )
    raise ValueError(f"Unknown prompt: {mode}")


def parse_selection(text, order):
    """Map one-based prompt IDs to source indices and fill missing slots by BM25."""
    ids = re.findall(r"\[(\d+)\]", text) or re.findall(r"\b\d+\b", text)
    indices = [order[int(i) - 1] for i in ids if 1 <= int(i) <= len(order)]
    return list(dict.fromkeys(indices + order))[:2]


def reader_prompt(pool, selected):
    return (
        "Answer the question with only a short answer, such as a name, date, "
        "number, or yes/no. Do not explain or give a full sentence. "
        "Use the passages when relevant.\n\n"
        f"Question: {pool.question}\n\nPassages:\n{evidence(pool, selected)}\n\nShort answer:"
    )


def predict(pool, weights, ask, *, method="selective", threshold=0.80, select_only=False):
    """ask(prompt, max_tokens) returns (response text, input plus output tokens)."""
    if method not in {"pair-logit", "selective", "set", "list"}:
        raise ValueError(f"Unknown method: {method}")
    if not 0 <= threshold <= 1:
        raise ValueError("The threshold must be in [0, 1].")

    limits = INFERENCE["max_tokens"]
    result = {}
    mode = method
    if method in {"pair-logit", "selective"}:
        pair, confidence = initial_pair(pool, weights)
        result.update(initial=list(pair), confidence=confidence)
        mode = "set" if method == "selective" and confidence < threshold else None

    tokens = 0
    if mode:
        text, tokens = ask(selection_prompt(pool, mode), limits[mode.title()])
        pair = parse_selection(text, pool.order)

    # Match reading order even when the selector returns the same pair in reverse.
    selected = [i for i in pool.order if i in pair]
    result.update(selected=selected, selection_calls=int(bool(mode)), tokens=tokens)
    if not select_only:
        text, tokens = ask(reader_prompt(pool, selected), limits["Reader"])
        result["answer"] = text.strip()
        result["tokens"] += tokens
    return result
