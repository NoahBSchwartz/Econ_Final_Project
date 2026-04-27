# AGENTS.md

You are an autonomous researcher. Goal: **maximize dev AUC** for predicting
whether a language model got a TriviaQA question right, using the model's
own hidden-state activations.

## Setup (once per run)

1. **Agree on a run tag** with the user (e.g. `apr22.8.20.am`). The branch
   `autoresearch/<tag>` must not already exist.
2. **Create the branch** from `main`:
   `git checkout -b autoresearch/<tag>`
3. **Read the in-scope files**:
   - `AGENTS.md` — this file
   - `README.md` — repo context + baseline numbers
   - `data.py` — dataset loader (read-only)
   - `probes.py` — reference probe classes (read-only; you may add new classes but do not break existing ones)
   - `method.py` — **the file you edit**
   - `run.py` — dev evaluator (read-only)
   - `splits/` — fixed train/dev/test indices (read-only; never regenerate)
4. **Confirm results.tsv exists** with a header row and a baseline entry. If
   missing, create it and run `python run.py` once to record the baseline.
5. Confirm setup with the user, then begin the loop.

## What you CAN do

- Edit `method.py` freely: change `MODEL`, `LAYER`, the `fit` function, the
  probe architecture, preprocessing, feature engineering, ensembling,
  nonlinear models — anything that still exposes
  `fit(X_train, y_train) -> obj with .decision_function(X)`.
- Add new probe classes to `probes.py` if useful.
- Import anything already installed (numpy, scipy, sklearn, torch if present).

## What you CANNOT do

- **Never touch the test set during the loop.** `X_te, y_te` from
  `load_split("test", ...)` is sealed. `final_eval.py` exists but is run
  exactly once at the very end, with user approval.
- Never modify `data.py`, `splits/`, `run.py`, or `final_eval.py`.
- Never regenerate splits.
- Never install new packages.

## Metric

`run.py` prints a summary including:
```
dev_auc:          0.681310
```

Extract with:
```
grep "^dev_auc:" run.log
```

Higher is better.

## results.tsv format

Tab-separated. 4 columns:
```
commit	dev_auc	status	description
```
- `commit` — 7-char git short hash
- `dev_auc` — float, 6 decimals; use `0.000000` for crashes
- `status` — `keep`, `discard`, or `crash`
- `description` — short note; NO TABS, NO COMMAS that look like tabs

Leave `results.tsv` untracked by git (already in `.gitignore`).

## The experiment loop

LOOP FOREVER:

1. Inspect current branch/commit and recent `results.tsv` entries.
2. Form one experimental idea. Edit `method.py` (and `probes.py` if needed).
3. `git add -A && git commit -m "<short description>"`
4. Run: `python run.py > run.log 2>&1`
   (redirect everything — do NOT tee or stream into context)
5. Read result: `grep "^dev_auc:" run.log`
   - If empty → crash. `tail -n 50 run.log` to diagnose. Fix typos and
     retry once or twice; otherwise log as `crash` and move on.
6. Append to `results.tsv`.
7. If `dev_auc` strictly improved over the previous best: **keep** the commit,
   branch advances.
8. If equal or worse: `git reset --hard HEAD~1` to discard, and try
   something else next iteration.

### Crashes & timeouts

A single `run.py` on CPU takes ~30s for logistic; heavier methods may take
longer. If a run exceeds 10 minutes, kill and treat as crash.

For crashes: obvious fixes (typo, missing import) → fix and rerun. Deeper
issues → log as `crash`, discard, move on.

### NEVER STOP

Once the loop begins, do not pause to ask the human if you should continue.
Do not ask "should I keep going?" or "is this a good stopping point?". The
human may be away and expects continuous work until they interrupt. If you
run out of ideas: re-read papers, re-examine which layers help most, try
different probe architectures, stack features across layers, try the other
model's activations, train on one model → test-label transfer, mean-pool
multiple tokens if available, etc. The loop runs until the human stops it.

## Finalization (only when user says to stop)

1. Pick the best-dev-AUC `keep` row.
2. `git checkout` that commit.
3. Run `python final_eval.py > final.log 2>&1` **exactly once**.
4. Report `test_auc` alongside the corresponding `dev_auc`.

## Ideas to start with

- Sweep `LAYER` across 1..n_layers.
- Sweep `C` in `LogisticProbe` (1e-3 to 1e2).
- Try `MODEL="llama"`.
- Concatenate activations from multiple layers.
- L1-penalized logistic.
- Small MLP probe.
- Feature = concat of activation + next-token entropy / log-prob (available
  at `../mvp/cache/activations/{model}/{next_tok_entropy,next_tok_logprob,answer_logprob}.npy`,
  indexed by the same positional order as `acts.npy`).
