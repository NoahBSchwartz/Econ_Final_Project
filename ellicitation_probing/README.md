# multi_agent_run

Autonomous-researcher setup (modeled after [karpathy/autoresearch](https://github.com/karpathy/autoresearch))
for probing hidden-state activations of Llama-3.1-8B-Instruct and
Qwen2.5-7B-Instruct to predict whether the model got a TriviaQA question right.

## Files

| file | role |
|---|---|
| `AGENTS.md` | instructions for the agent — **read this first** |
| `data.py` | split loader; read-only |
| `probes.py` | reference probe classes |
| `method.py` | **the file the agent edits** |
| `run.py` | fit on train, score on dev (prints `dev_auc:`) |
| `final_eval.py` | sealed test evaluation — run **once** at the end |
| `baseline.ipynb` | layer sweep reference |
| `results.tsv` | experiment log (gitignored) |
| `splits/` | fixed 80/10/10 stratified indices; never regenerate |

## Data

Activations live at `../mvp/cache/activations/{llama,qwen}/acts.npy`
(shape `(15228, n_layers+1, hidden_dim)`, mmapped). Labels come from
`../mvp/cache/data/full.parquet`. qids align across both models, so the
same split indices work for both.

- train: 12,181 · dev: 1,521 · test: 1,526
- Base rates: llama≈0.705 correct, qwen≈0.635 correct

## Baseline

`python run.py` with the shipped `method.py` (logistic, qwen L12):

```
dev_auc:          0.6813
```

## Agent workflow (summary)

1. `git checkout -b autoresearch/<tag>`
2. Loop: edit `method.py` → commit → `python run.py > run.log 2>&1` →
   grep `dev_auc` → keep commit if better, else `git reset --hard HEAD~1` →
   append to `results.tsv`.
3. Stop on user signal; run `python final_eval.py` exactly once on the
   best-dev commit.

See `AGENTS.md` for the full protocol.
