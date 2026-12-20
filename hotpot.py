"""Read HotpotQA distractor splits or custom question pools."""

import hashlib
import json
import re
import unicodedata
from collections.abc import Iterator
from pathlib import Path


def _hotpot(path: Path, *, hard_only: bool = False) -> Iterator[dict]:
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    with pq.ParquetFile(path) as source:
        for batch in source.iter_batches(batch_size=256):
            if hard_only:
                batch = batch.filter(pc.equal(batch.column("level"), "hard"))
            for row in batch.to_pylist():
                context = row["context"]
                titles = context["title"]
                gold = set(row["supporting_facts"]["title"])
                docs = [
                    [title, " ".join(s.strip() for s in sentences if s.strip())]
                    for title, sentences in zip(titles, context["sentences"], strict=True)
                ]
                yield {
                    "id": row["id"],
                    "question": row["question"],
                    "docs": docs,
                    "answers": [row["answer"]],
                    "support": [i for i, title in enumerate(titles) if title in gold],
                }


def read_examples(path: Path) -> Iterator[dict]:
    """JSONL rows require question and docs. Labels are optional."""
    if path.suffix.lower() == ".parquet":
        yield from _hotpot(path)
        return
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not {"question", "docs"} <= row.keys():
                raise ValueError(f"{path}:{number} requires question and docs")
            row.setdefault("id", str(number))
            yield row


def training_examples(paths: list[Path]) -> list[dict]:
    """Rebuild the paper's fit split from both HotpotQA training shards."""

    def sort_key(row):
        return hashlib.sha256(("JIIS/20261215/" + row["id"]).encode()).digest()

    rows = (row for path in paths for row in _hotpot(path, hard_only=True))
    unique = {}
    for row in sorted(rows, key=sort_key):
        text = unicodedata.normalize("NFKC", row["question"]).casefold()
        unique.setdefault(re.sub(r"\W+", " ", text).strip(), row)
    if len(unique) != 15_661:
        raise ValueError(f"Expected 15,661 distinct hard questions, found {len(unique)}")
    # Reserve 200 questions for exploration and 300 for the independent check.
    return list(unique.values())[500:]
