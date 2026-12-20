"""Decompose gains and errors by reference and predicted title matches.

The reference-based strata are retrospective. All branches are frozen, with
no fitting or policy changes. For each source of the stratification the two
rows marked kept and the two rows marked deferred partition feasible pairs.
"""
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from summarize import load, main, root, read, tables, metric, ci
from structure import signature


def visible(q, selection):
    heads, link = signature(q, selection)
    return int(heads == 2 or link)


def run(split):
    d = {m: x.set_index("id").sort_index() for m, x in load(split).groupby("method")
         if m in ("full", "set", main)}
    u, s, a = (d[k] for k in ("full", "set", main))
    assert u.index.equals(s.index) and u.index.equals(a.index)
    feasible = a.n_gold == 2
    keys = a.index[feasible]
    u, s, a = u.loc[keys], s.loc[keys], a.loc[keys]
    called = a.calls == 1
    assert np.array_equal(called.values, (u.confidence < .8).values)
    assert np.array_equal(a.answer_key, np.where(called, s.answer_key, u.answer_key))
    pairs = {m: frame.selected.to_dict() for m, frame in [("static", u), ("always", s)]}
    flags = {}
    for q in read(root / f"04_Data/{split}.jsonl"):
        i = q["id"]
        if i not in pairs["static"]:
            continue
        flags[i] = dict(reference=visible(q, q["support"]),
                        **{m: visible(q, list(map(int, v[i].split()))) for m, v in pairs.items()})
    assert len(flags) == len(a)
    view = pd.DataFrame.from_dict(flags, orient="index").loc[keys]
    assert np.array_equal(a.gold_visible.values, view.reference.values)
    view["deferred"] = called.astype(int)
    view["static_confidence"] = u.confidence
    view["static_complete"] = u.complete
    view["always_complete"] = s.complete
    view["selective_complete"] = a.complete
    view["selective_f1_delta"] = a.f1 - s.f1
    view.to_csv(metric / f"{split}_visibility.csv", index_label="id")
    rows = []
    for source in ("reference", "static"):
        for flag in (1, 0):
            mask = view[source] == flag
            for branch, subgroup in [("all", mask), ("kept", mask & ~called), ("deferred", mask & called)]:
                n = int(subgroup.sum())
                if not n:
                    continue
                r = dict(split=split, source=source, visible=flag, branch=branch, n=n, total=len(a),
                         mean_confidence=u.confidence[subgroup].mean(), calls=int(called[subgroup].sum()),
                         reference_visible=int(view.reference[subgroup].sum()),
                         static_visible=int(view.static[subgroup].sum()),
                         always_visible=int(view.always[subgroup].sum()),
                         missing_one=int(((s.n_hits == 1) & subgroup).sum()),
                         repaired=int(((s.n_hits == 1) & (a.complete == 1) & subgroup).sum()))
                for k in ("complete", "f1"):
                    for label, frame in [("static", u), ("always", s), ("selective", a)]:
                        r[f"{label}_{k}"] = frame[k][subgroup].mean()
                    diff = (a[k] - s[k])[subgroup].to_numpy()
                    lo, hi = ci(diff, f"{split}/visibility/{source}/{flag}/{branch}/{k}")
                    r.update({f"{k}_wins": int((diff > 0).sum()), f"{k}_losses": int((diff < 0).sum()),
                              f"{k}_delta": diff.mean(), f"{k}_lo": lo, f"{k}_hi": hi,
                              f"{k}_contribution": diff.sum() / len(a)})
                rows.append(r)
    t = pd.DataFrame(rows)
    for source in ("reference", "static"):
        for part in ["all", "branches"]:
            sub = t[(t.source == source) & ((t.branch == "all") == (part == "all"))]
            assert sub.n.sum() == len(a) and sub.calls.sum() == called.sum()
            for k in ("complete", "f1"):
                np.testing.assert_allclose(sub[f"{k}_contribution"].sum(), (a[k] - s[k]).mean(), atol=1e-12)
    t.to_csv(tables / f"{split}_visibility.csv", index=False)
    print(t[["split", "source", "visible", "branch", "n", "calls", "reference_visible", "static_visible",
             "mean_confidence", "static_complete", "always_complete", "complete_delta", "f1_delta"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        for name in sys.argv[1:]:
            run(name)
