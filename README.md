# Selective reranking for multi-hop question answering with a two-passage budget

The [conditional logit ranker](configs/pair_logit.json) scores every passage pair. Below 0.80 confidence, an LLM selects two passages from the full pool. The reader sees the selected pair in BM25 order.

## Quick start

Use Python 3.12 and the [HotpotQA distractor](https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/1908d6afbbead072334abe2965f91bd2709910ab/distractor) validation file. Pair logit runs offline and recovers both supporting passages on 84.12% of validation questions.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python run.py validation-00000-of-00001.parquet --method pair-logit --select-only > pairs.jsonl
```

## Question answering

Start [llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b13304) with [Qwen3-4B Q8_0](https://huggingface.co/Qwen/Qwen3-4B-GGUF/blob/bc640142c66e1fdd12af0bd68f40445458f3869b/Qwen3-4B-Q8_0.gguf). Model revisions and decoding settings are in [inference.json](configs/inference.json).

```bash
llama-server -m Qwen3-4B-Q8_0.gguf --alias qwen3-4b --jinja --parallel 1 --ctx-size 16384 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0
```

Run `selective`, `pair-logit`, `set` or `list` in a second terminal.

```bash
python run.py validation-00000-of-00001.parquet --method selective > predictions.jsonl
```

Custom JSONL rows need a `question` and a `docs` list of `[title, text]` pairs. Output indices start at zero.

## Training

Refit on both HotpotQA training shards. Use `--weights fitted.json` with `run.py` to load the result.

```bash
python train.py train-00000-of-00002.parquet train-00001-of-00002.parquet --output fitted.json
```
