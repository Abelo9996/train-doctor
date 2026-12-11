# train-doctor

Training profiler for Python. Find the slow step, test a reversible fix, and check that time improves while loss stays within tolerance.

![train-doctor fix on examples/fix_targets/mnist_cnn: 2.16x faster, loss unchanged](https://raw.githubusercontent.com/Abelo9996/train-doctor/main/examples/fix_targets/mnist_cnn/mnist_cnn.card.png)

```bash
uvx train-doctor fix -- python train.py            # profile, try the fixes, prove the winner
uvx train-doctor profile -- python train.py        # or just: where does step time go?
uvx train-doctor compare --baseline "python train.py" --candidate "python train_fixed.py"  # did a change help?
uvx train-doctor setup --agent claude              # give your coding agent the MCP tools
```

`fix` profiles the command, turns the top findings into the changes it can apply on its own, measures
each one against the original with a paired, noise-aware benchmark, keeps only the clear winners, checks
the loss trajectory is unchanged, and ends with "before -> after, Nx faster, loss unchanged" plus a
reversible patch and a result card. If nothing clears the bar it says "no proven win" and lists what it
tried. It never reports a speedup the benchmark did not confirm.

Run it from the environment that has your training dependencies (an activated venv or conda env), or
give the interpreter's full path: `uvx train-doctor fix -- .venv/bin/python train.py`. A bare `python`
is resolved to the target repo's `.venv`/`venv` or poetry interpreter automatically. train-doctor
doesn't install torch; it runs your command with your interpreter. It needs [uv](https://docs.astral.sh/uv/)
for `uvx` (or `pip install train-doctor`; add `[card]` for PNG cards). A profile takes a few seconds past
your script's startup; a full `fix` takes a few minutes.

## What `fix` can prove, and what it only suggests

`fix` applies a change by injecting it into the candidate run, so the baseline and candidate are the same
unchanged command and only the injected setting differs. That keeps the set of automatic changes small
and safe:

| Change | Applied by `fix` | Notes |
|---|---|---|
| DataLoader `num_workers` | yes | Loss-neutral: with `persistent_workers=False` the shuffle RNG advances as single-process. |
| `pin_memory`, cuDNN autotuning | yes, on CUDA | These paths still need verification on NVIDIA hardware. |
| `persistent_workers` | suggested | Avoids re-spawning workers per epoch but changes the per-epoch shuffle order. |
| mixed precision, `torch.compile`, device move, removing per-step `.item()`/sync points | suggested, or with `--agent` | Need a source change. `fix --agent claude` (or `codex`) asks that agent CLI to make one at a time and proves each with a compare; batch size is left as a suggestion because it changes the effective training. |

Everything `fix` applies is also written as a reversible unified diff against your script (applied with
`--keep`, otherwise left as a patch file).

With `fix --agent claude` the agent makes the source-edit changes above, one at a time, in a scratch copy;
each is kept only if `compare` finds it faster with the loss within tolerance, and reverted otherwise. It
prints the plan and a cost estimate first and spends nothing without `--yes`.

## `fix` on real scripts

Two sets of runs, all on an Apple M4 (10 cores, 16 GB), torch 2.14.1.

**Unmodified third-party scripts** ([pytorch/examples](https://github.com/pytorch/examples), the honest
test, written with no knowledge of this tool; full reports in
[examples/external_fix_targets](examples/external_fix_targets)):

- `mnist_rnn/main.py` (GRU, runs on CPU by default with `num_workers=0`): plain `fix` proved
  `num_workers=5` at **1.30x** (95% interval 1.18 to 1.90, 5 of 5 pairs), **loss identical**, and wrote the
  one-line patch and card. No agent needed.
- `mnist/main.py` (CNN on MPS, already uses workers + pin_memory): plain `fix` had only suggestions.
  `fix --agent claude --yes` then had the agent add `torch.compile` (1.22x) and autocast float16 (1.32x);
  both were faster and both were **reverted by the loss check** (each moved the loss past the 5% tolerance),
  so `fix` reported no proven loss-preserving win. The compare and loss check are the guardrail.

**A synthetic script written for this project** ([examples/fix_targets/mnist_cnn](examples/fix_targets/mnist_cnn)),
a small MNIST-style CNN whose dataset generates and blurs each image in `__getitem__` with `num_workers=0`:


```text
$ train-doctor fix -- .venv/bin/python examples/fix_targets/mnist_cnn/train.py
Profiling .venv/bin/python examples/fix_targets/mnist_cnn/train.py
Trying DataLoader workers (num_workers=5)
  [3/12] pair 1 of 5, baseline: 7337.8 samples/s in 4.5 s, about 52 s left
  [4/12] pair 1 of 5, candidate: 16009.1 samples/s in 8.5 s, about 51 s left
  ...
  DataLoader workers (num_workers=5): keep (candidate is faster (2.16x, 95% interval 1.46 to 2.23,
  won 5 of 5 pairs) and the loss trajectory is identical)

mnist_cnn: 7,375.6 -> 16,000.3 samples/s, 2.16x faster (95% interval 1.46 to 2.23), loss unchanged.

proven change: num_workers=5
patch: .train-doctor/fix_targets/train.fix.patch (apply: git apply <patch>; reverse: git apply -R <patch>)
card: mnist_cnn.card.png and mnist_cnn.card.svg
```

The proof is a paired comparison: five times it ran the unchanged command and the same command with the
workers injected, back to back, and the candidate won every pair with the loss byte-for-byte identical.
The patch it wrote changes one line (`num_workers=args.num_workers` -> `num_workers=5`). On two other
synthetic scripts in [examples/fix_targets](examples/fix_targets) (a char-level LSTM on CPU, a compute-bound
tabular MLP) `fix` found no change it could apply on its own and said "no proven win", with the real findings
listed as suggestions, instead of reporting a comparison it would have to call inconclusive.

## Example output

[Example output in the reference](docs/REFERENCE.md#example-output).

<a id="one-stalled-run"></a>
[One stalled run](docs/REFERENCE.md#one-stalled-run)

## Use it with your agent

[Use it with your agent in the reference](docs/REFERENCE.md#use-it-with-your-agent).

## How it works

[How it works in the reference](docs/REFERENCE.md#how-it-works).

## Setup for agents

[Setup for agents in the reference](docs/REFERENCE.md#setup-for-agents).

## What it can't do

A fix is judged on the measured command and sampled loss trajectory. Provide a reproducible training command to compare runs.

[What it can't do in the reference](docs/REFERENCE.md#what-it-cant-do).

## Privacy and safety

Everything runs locally. train-doctor makes no network requests and sends nothing anywhere. It runs the
command you give it with your permissions, and writes to `.train-doctor/runs/` (or `--out`). Reports
replace your home directory with `~`. `setup` changes only the files it lists, and only after `--yes`.

## License

MIT, see [LICENSE](LICENSE).
