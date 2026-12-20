"""Run two-passage question answering on HotpotQA or custom JSONL pools."""

import argparse
import json
import re
import string
import sys
from collections import Counter
from itertools import islice
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from features import Pool
from hotpot import read_examples
from rerank import CONFIG, INFERENCE, load_weights, predict


def request_body(model, prompt, limit):
    return {
        "model": model,
        "messages": [{"role": INFERENCE["role"], "content": prompt}],
        "max_tokens": limit,
        **{k: INFERENCE[k] for k in ("temperature", "top_k", "seed", "chat_template_kwargs")},
    }


def chat_client(url, model):
    http = build_opener(ProxyHandler({}))

    def ask(prompt, limit):
        body = json.dumps(request_body(model, prompt, limit)).encode()
        request = Request(url, data=body, headers={"Content-Type": "application/json"})
        with http.open(request, timeout=180) as response:
            reply = json.load(response)
        message = reply["choices"][0]["message"]
        if message.get("reasoning_content"):
            raise ValueError("Expected a response with thinking disabled.")
        usage = reply["usage"]
        return message["content"], usage["prompt_tokens"] + usage["completion_tokens"]

    return ask


def normalize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def token_f1(pred, gold):
    if pred != gold and {pred, gold} & {"yes", "no", "noanswer"}:
        return 0.0
    a, b = pred.split(), gold.split()
    hits = sum((Counter(a) & Counter(b)).values())
    return 2 * hits / (len(a) + len(b)) if hits else 0.0


def metrics(row, result):
    """HotpotQA answer scores and passage-level retrieval metrics."""
    scores = {}
    if row.get("support"):
        gold = set(row["support"])
        hits = len(gold.intersection(result["selected"]))
        scores["recall"] = hits / len(gold)
        if len(gold) == 2:
            scores["complete"] = int(hits == 2)
    if row.get("answers") and "answer" in result:
        pred = normalize(result["answer"])
        answers = [normalize(s) for s in row["answers"]]
        scores["em"] = int(pred in answers)
        scores["f1"] = max(token_f1(pred, a) for a in answers)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="HotpotQA Parquet or JSONL with question and docs")
    parser.add_argument(
        "--method", choices=["selective", "pair-logit", "set", "list"], default="selective"
    )
    parser.add_argument("--weights", type=Path, default=CONFIG / "pair_logit.json")
    parser.add_argument("--threshold", type=float, default=0.80)
    parser.add_argument("--model", default="qwen3-4b", help="Model alias in llama-server")
    parser.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    parser.add_argument("--select-only", action="store_true", help="Skip the answer call")
    parser.add_argument("--limit", type=int, help="Process only the first N questions")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    ask = chat_client(args.url, args.model)
    weights = load_weights(args.weights)
    totals, counts = Counter(), Counter()
    for row in islice(read_examples(args.input), args.limit):
        pool = Pool(row["question"], row["docs"])
        result = predict(
            pool,
            weights,
            ask,
            method=args.method,
            threshold=args.threshold,
            select_only=args.select_only,
        )
        scores = metrics(row, result)
        print(json.dumps({"id": row["id"], **result, **scores}))
        values = {"tokens": result["tokens"], "selection_calls": result["selection_calls"]}
        values.update({k: 100 * v for k, v in scores.items()})
        totals.update(values)
        counts.update(values.keys())

    if not counts:
        parser.error("No questions found")
    summary = {k: round(v / counts[k], 4) for k, v in totals.items()}
    print(json.dumps({"questions": counts["tokens"], **summary}), file=sys.stderr)


if __name__ == "__main__":
    main()
