# Dataset Layout

Datasets are intentionally excluded from this repository. Set
`TOPOEVO_DATA_ROOT` or a dataset-specific environment variable to point to
local copies.

The default layout is:

```text
data/
├── MMLU/data/{dev,val,test}/*.csv
├── AQuA/{train,dev,test}.json
├── SVAMP/data/mawps-asdiv-a_svamp/{train,dev}.csv
├── SVAMP/SVAMP.json
├── GSM8K/{train,test,train_socratic,test_socratic}.jsonl
├── MAWPS/{MultiArith,SingleOp,AddSub}.json
└── HumanEval/humaneval-py.jsonl
```

Each dataset directory can be overridden independently, for example:

```bash
export TOPOEVO_MMLU_DATA_DIR=/path/to/MMLU
export TOPOEVO_GSM8K_DATA_DIR=/path/to/grade_school_math/data
```

