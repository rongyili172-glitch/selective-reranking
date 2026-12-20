"""Fit the 22-feature conditional logit ranker on HotpotQA."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from features import FEATURE_NAMES, Pool, pair_features
from hotpot import training_examples


def design_matrix(rows):
    matrices, lengths, labels = [], [], []
    for row in rows:
        pairs, x = pair_features(Pool(row["question"], row["docs"]))
        matrices.append(x)
        lengths.append(len(pairs))
        labels.append(pairs.index(tuple(sorted(row["support"]))))
    x = np.vstack(matrices)
    if x.shape != (678_486, 22):
        raise ValueError(f"Expected 678,486 pairs and 22 features, got {x.shape}")
    starts = np.cumsum([0] + lengths[:-1])
    return x, starts, starts + labels


def fit(x, starts, gold, l2=1.0):
    """Minimize summed negative log likelihood with one softmax per question."""
    sizes = np.diff(np.r_[starts, len(x)])
    group = np.repeat(np.arange(len(starts)), sizes)
    observed = x[gold].sum(axis=0)

    def objective(weights):
        scores = x @ weights
        peaks = np.maximum.reduceat(scores, starts)
        unnormalized = np.exp(scores - peaks[group])
        totals = np.add.reduceat(unnormalized, starts)
        loss = np.sum(peaks + np.log(totals) - scores[gold])
        gradient = (unnormalized / totals[group]) @ x - observed
        return loss + 0.5 * l2 * (weights @ weights), gradient + l2 * weights

    result = minimize(
        objective,
        np.zeros(x.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 350, "ftol": 1e-12, "gtol": 1e-6},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(result.message)
    return result.x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", type=Path, nargs=2, metavar="TRAIN_PARQUET")
    parser.add_argument("--output", type=Path, default=Path("fitted.json"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")

    rows = training_examples(args.shards)
    with threadpool_limits(limits=1):
        weights = fit(*design_matrix(rows))
    model = {
        "features": FEATURE_NAMES,
        "weights": weights.tolist(),
        "n": len(rows),
        "lambda_l2": 1.0,
    }
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(model, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
