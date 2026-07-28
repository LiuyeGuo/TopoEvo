# TopoEvo

This repository is an anonymized research artifact. Author and affiliation
metadata are intentionally omitted for double-blind review.

TopoEvo evolves directed acyclic communication topologies for multi-agent
reasoning, stores retained topologies as a reusable library, and retrieves a
task-adaptive topology at inference time.

This release contains only the core implementation. Datasets, experiment
outputs, logs, model weights, baseline repositories, and paper artifacts are
intentionally excluded.

## Core Pipeline

1. Sample an initial population of agent configurations and DAG topologies.
2. Execute every genotype on a training batch and record task-level hits,
   token/API cost, and communication edges.
3. Apply Pareto-based selection, crossover, mutation, optional controller
   guidance, legality repair, and retained-topology selection.
4. Build one topology-library record per retained topology from its solved
   support tasks, aggregated TaskCard, semantic embedding, need embedding,
   fitness, and cost profile.
5. Retrieve and execute a topology for each test query using semantic, need,
   hybrid, or cost-aware hybrid reranking.

## Repository Layout

```text
topoevo/
├── adapters/       # Task adapters
├── agents/         # Agent node implementations
├── datasets/       # Data loaders only; no dataset files
├── evolution/      # Selection, crossover, mutation, controller, outputs
├── graph/          # DAG construction and execution
├── individual/     # Genotype and topology representations
├── llm/            # OpenAI-compatible LLM backends and accounting
├── prompt/         # Dataset-specific role prompts
├── train/          # Training entry points
├── test/           # Retrieval evaluation entry points
├── tools/          # Coding and Wikipedia tools used by agents
└── validation/     # TaskCards, embeddings, topology library, retrieval
```

## Installation

Python 3.10 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.example .env
```

## Configuration

API credentials and filesystem locations are configured through `.env` or
environment variables. No machine-specific absolute path is required.

```bash
TOPOEVO_DATA_ROOT=./data
TOPOEVO_OUTPUT_ROOT=./outputs
DEEPSEEK_API_KEY=...
DEEPSEEK_BASE_URL=https://api.deepseek.com/v1
```

See [data/README.md](data/README.md) for the expected dataset layout and
dataset-specific path overrides.

## Training

MMLU:

```bash
python run.py \
  --split dev \
  --subset high_school \
  --limit 10 \
  --pop-size 20 \
  --generations 30 \
  --out outputs/mmlu_train
```

Other supported tasks:

```bash
python -m topoevo.train.aqua_train --out-root outputs/aqua_train
python -m topoevo.train.svamp_train --out-root outputs/svamp_train
python -m topoevo.train.gsm8k_train --out-root outputs/gsm8k_train
python -m topoevo.train.mawps_train --out-root outputs/mawps_train
python -m topoevo.train.humaneval_train --out-root outputs/humaneval_train
```

Use `--help` on an entry point to inspect sampling, population, generation,
concurrency, and early-stop options.

## Retrieval Evaluation

MMLU:

```bash
python -m topoevo.validation.runner \
  --method hybrid_rerank \
  --train-results outputs/mmlu_train \
  --split val \
  --out outputs/mmlu_eval
```

Dataset-specific retrieval evaluation follows the same pattern:

```bash
python -m topoevo.test.aqua_test \
  --method hybrid_rerank \
  --train-results outputs/aqua_train \
  --out outputs/aqua_eval
```

Equivalent entry points are available for `svamp_test`, `gsm8k_test`,
`mawps_test`, and `humaneval_test`.

## Output Files

Training writes genotype, objective, Pareto, task-elite, and retained-topology
records. Retrieval evaluation writes the topology library, predictions,
retrieval traces, selected-topology statistics, and evaluation summaries.

Generated files belong under `outputs/` and are ignored by Git.
