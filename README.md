# ReTree

**Paper:** coming soon.

Target examples: [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B),
[Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) |
DFlash reference: [z-lab/dflash](https://github.com/z-lab/dflash)

ReTree is a training-free inference-time method for budget-efficient tree
speculative decoding with DFlash-style block draft models.

ReTree builds a request-aware speculative tree under a fixed node budget and
uses target-gated recovery to safely accept additional sibling tokens after the
first tree mismatch.

The code supports Qwen3-4B and Qwen3-8B DFlash draft checkpoints, DDTree-style
tree verification, and distributed benchmarking over math, code, and chat
tasks.

## Overview

![ReTree overview](assets/retree_overview.png)

At each decoding round, ReTree drafts a block distribution, constructs a
budgeted token tree, verifies the tree with one target-model pass, then commits
the longest target-supported path. If verification stops at a mismatch, the
recovery module can accept an alternative sibling only when the evolving
recovery memory and target logits both support it.

![Examples of scored sibling branches left unused by exact matching](assets/retree_near_misses.png)

![Request-local path guidance and candidate allocation](assets/retree_path_guidance.png)

In the benchmark logs, the full ReTree configuration is:

```bash
DDTREE_TREE_STRATEGY=rank_gated_ngram
python benchmark.py --methods dflash,ddtree,retree --recovery-memory-file ...
```

The printed method name `ReTree` is the full path-guided tree plus
target-gated recovery path. Plain `DDTree` under `rank_gated_ngram` is the
path-guided tree without recovery.

## Recovery Memory Lifecycle

ReTree initializes a fixed recovery prior with a forward-only calibration pass
on training data disjoint from evaluation. It records only top-ranked,
non-stop sibling divergences exposed when exact tree following actually stops.
The released pipeline uses GSM8K train, the complete original MATH train split,
MBPP train, and CNN/DailyMail train, then removes normalized-prompt collisions
against all evaluation tasks before calibration.

Each benchmark run reloads the same fixed prior and enables causal online
evolution by default. At a mismatch, frequency gates are snapshotted before the
current sibling-target pairs are added to the online delta, so an event cannot
make itself recoverable. Distributed workers synchronize completed deltas
before the next request batch. Use `--no-recovery-online-update` only for the
offline-prior-only ablation.

## Results

The table below reproduces the NVIDIA H100 results from Table 1 of the paper.
It reports Qwen3-4B and Qwen3-8B results at temperatures 0.0 and 1.0 over
GSM8K, MATH-500, AIME25, HumanEval, MBPP, LiveCodeBench, and MT-Bench. All
tree methods use a 16-node budget, and DFlash uses block size 16. Each cell
shows decoding speedup over autoregressive decoding and mean accepted length
per verification round. Decode timing excludes target prompt prefill and the
initial draft stage for speculative methods.

![Main low-budget results](assets/results.png)

![Task-level speedup and accepted length for Qwen3-4B at temperature 0](assets/retree_benchmark_overview.png)

## Budget Sweep

![Budget sweep](assets/retree_budget_sweep.png)

The Qwen3-4B sweep on NVIDIA H100 compares DDTree, DominoTree, and ReTree
over tree budgets 16, 32, 64, 128, and 256. ReTree leads both baselines in
decoding speedup at both temperatures across the tested budgets. The lower
panels show pre-verification latency per round and the same cost per accepted
token.

Full numeric values are in [the budget-sweep CSV](assets/qwen3_4b_budget_sweep.csv).

## Recovery Statistics

![Recovered tokens](assets/retree_recovery_counts.png)

Recovered-token counts show where Target-Gated Sibling Recovery contributes
extra accepted tokens after a mismatch. Counts are reported over the logged
Qwen3-4B temperature-0.0 five-task subset. The numeric values are stored in
`assets/recovery_counts_qwen3_4b_t0.csv`.

## Setup

Install dependencies that match your CUDA and PyTorch environment:

```bash
pip install -r requirements.txt
```

For best DFlash draft performance, install FlashAttention separately if your
GPU and PyTorch build support it. The repository defaults to SDPA for target
tree verification.

## Quick Start

Run one benchmark with path-guided tree construction and a calibrated recovery
memory:

```bash
DDTREE_TREE_STRATEGY=rank_gated_ngram \
DDTREE_NGRAM_BETA=0.15 \
DDTREE_NGRAM_RANK_CAP=8 \
torchrun --nproc_per_node=4 benchmark.py \
  --dataset gsm8k \
  --max-samples 128 \
  --model-name-or-path Qwen/Qwen3-8B \
  --draft-name-or-path z-lab/Qwen3-8B-DFlash-b16 \
  --block-size 16 \
  --tree-budget 16 \
  --max-new-tokens 2048 \
  --temperature 0.0 \
  --methods dflash,ddtree,retree \
  --recovery-memory-file recovery_memory/alltask/train_disjoint_v1/8B/tb16/recovery_alltask_8B_tb16.json \
  --recovery-online-update \
  --recovery-freq-threshold 6 \
  --recovery-threshold 0.01 \
  --recovery-record-top-k 8 \
  --recovery-rescue-top-k 8
```

Build one task-domain prior file:

```bash
DDTREE_TREE_STRATEGY=rank_gated_ngram \
python retree_calibrate.py \
  --model-name-or-path Qwen/Qwen3-8B \
  --draft-name-or-path z-lab/Qwen3-8B-DFlash-b16 \
  --block-size 16 \
  --tree-budget 16 \
  --dataset gsm8k_train \
  --max-samples 2000 \
  --max-new-tokens 512 \
  --temperature 0.6 \
  --record-top-k 8 \
  --dedupe-against gsm8k,math500,aime25,humaneval,mbpp,livecodebench,mt-bench \
  --output-file recovery_memory/calibration/train_disjoint_v1/8B/tb16_rankcap8/recovery_gsm8k_train_2000_8B_tb16.json
```

The full experiment launcher is configurable by environment variables:

```bash
MODEL_LIST="4B 8B" \
TB_LIST="16 32 64 128 256" \
MODEL_PATH_4B=/path/to/Qwen3-4B \
DRAFT_PATH_4B=/path/to/Qwen3-4B-DFlash-b16 \
MODEL_PATH_8B=/path/to/Qwen3-8B \
DRAFT_PATH_8B=/path/to/Qwen3-8B-DFlash-b16 \
LOCAL_DATASETS_ROOT=/path/to/huggingface-cache \
bash run_all.sh
```

Generated logs, recovery-memory files, and raw experiment notes are ignored by
git.

## Tree Strategy Knobs

- `DDTREE_TREE_STRATEGY=heap`: original DDTree heap construction.
- `DDTREE_TREE_STRATEGY=ngram`: request-local n-gram bonus for all candidate ranks.
- `DDTREE_TREE_STRATEGY=rank_gated_ngram`: n-gram bonus only for top-ranked
  candidate tokens; this is the default ReTree tree-construction variant.
- `DDTREE_NGRAM_BETA`: path-continuity bonus scale, default `0.15`.
- `DDTREE_NGRAM_RANK_CAP`: maximum candidate rank eligible for n-gram bonus,
  default `8`.
- `DDTREE_NGRAM_MAX_N`: maximum n-gram length, default `4`.
- `DDTREE_NGRAM_CONTEXT_WINDOW`: context window for local n-gram counts,
  default `2048`.

## Repository Layout

- `benchmark.py`: distributed benchmark entry point.
- `retree_calibrate.py`: disjoint-data initialization of the fixed recovery prior.
- `ddtree.py`: tree construction, one-pass verification, and cache compaction.
- `retree.py`: ReTree decoding path with target-gated sibling recovery.
- `dflash.py`: linear DFlash speculative decoding baseline.
- `model/recovery.py`: fixed prior, online delta, and target-logit consistency gate.
- `model/dflash.py`: DFlash draft model implementation.
- `run_all.sh`: full calibration, all-task memory build, benchmark, and log-summary pipeline.

## Related Work

- [DFlash](https://github.com/z-lab/dflash): block diffusion drafting for
  speculative decoding.
- DDTree-style dynamic tree verification: tree-structured verification for
  draft continuations under a fixed node budget.
- DominoTree: high-acceptance tree construction with a larger construction-cost
  profile in the budget sweep.

## License

This project is released under the Apache License 2.0. See `LICENSE`.
