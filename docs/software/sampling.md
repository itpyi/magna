# Sampling methods

A run draws random faults, and for tasks with external decoders also draws the
measurement bits those decoders read. Two independent choices control these draws:
the *noise proposal* (physical or importance) and the *history sampler*
(`affine_support` or `exact_marginal`). Everything else in a draw is exact.

The experimental [CUDA sampler](cuda.md) runs physical and importance sampling of supported tasks on an NVIDIA GPU.

## Physical sampling

By default faults are drawn from the error model declared in the circuit.
No configuration is needed:

```python
from magna import run

result = run("physical.magna", ideal_state="ideal.magna", shots=1000, seed=7)
```

Each draw contributes its exact accepted mass and error mass; estimates are plain means.
Physical sampling is the right choice when failures are frequent enough to appear
in the available shots.

## Importance sampling

When logical failures come from rare combinations of faults, most physical draws contain
no fault and contribute nothing to the error estimate.
Importance sampling multiplies every eligible error probability by a common `proposal_scale`
and corrects each draw by its exact likelihood ratio, so the estimates stay unbiased.

```python
from magna import run

result = run(
    "physical.magna",
    ideal_state="ideal.magna",
    sampling={"method": "importance", "proposal_scale": "10"},
    shots=1000,
    seed=7,
)
```

On the command line, save the same object as `sampling.json`:

```sh
magna run physical.magna --ideal-state ideal.magna --sampling sampling.json --shots 1000 --seed 7
```

`sampling` is run configuration: it changes neither the circuit's error model nor the task.
`{"method": "physical"}` is the explicit default.

### What the scale changes

For every eligible noise category with physical total error probability `p`,
the proposal uses `q = proposal_scale * p`. Relative rates between channels and the
proportions of alternatives within a channel are preserved.

| Category | Under the proposal |
|---|---|
| Unguarded Pauli channel or correlated chain with `0 < p < 1` | Total probability scaled |
| Measurement report flip with `0 < p < 1` | Scaled |
| Probability exactly 0 or 1 | Unchanged |
| Channel guarded by a `rec` or `ctrl` bit ([conditional error channel](noise.md#conditional-error-channels)) | Unchanged |
| Decoder-input bits, ideal target, recovery | Unchanged |

`proposal_scale` is an exact rational, given as a decimal or fraction string.
Every scaled probability must stay below one; otherwise the configuration is rejected.
The result's `sampling` section reports how many categories were scaled and how many were left unchanged.

### Weights

A category with physical probability `p` and proposal probability `q` contributes
a factor `p/q` when its error occurs and `(1-p)/(1-q)` when it does not.
The product over categories is the draw's noise weight `w`.
Estimates are `mean(w * acceptance)` and `mean(w * error)`, and the conditional error is their ratio.
Weighted acceptance is not clipped: finite-sample estimates can exceed one even for an always-accepted task.
`weights.ess` reports `(sum w)^2 / sum(w^2)` over the draws used for [weight diagnostics](#weight-diagnostics).

### Choosing the scale

A good scale makes the typical draw contain about as many faults as a typical failure needs.
Too small a scale wastes draws on fault-free runs; too large a scale produces heavy-tailed
weights and expensive multi-fault draws.
Compare the standard error of your target quantity at equal computation time,
and state the scale with every importance-sampled result.

`tests/fixtures/importance-sampling` has an exact error of 0.001 and a supplied scale of 100.

## History samplers

For tasks with external decoders, guarded error channels or `sample_records`, some measurement bits
must be sampled. Two methods are available; both are unbiased and both use the same task.

| Method | How it draws | Weight |
|---|---|---|
| `affine_support` (default) | Proposes a history uniformly from a linear family known to contain every possible history, then evaluates that history exactly | Physical history probability divided by proposal probability |
| `exact_marginal` | Draws each needed bit from its exact conditional probability | None |

The affine-support method avoids a conditional marginal query for every sampled bit, at the price
of a reweighting that adds variance; which one wins depends on the task, and kappa and the pilot
below measure it. Select with `--history-sampler exact_marginal` or `options={"history_sampler": "exact_marginal"}`.
The runner never switches methods on its own.
Tasks whose feedback is all affine and that request no records sample only faults,
and this setting has no effect; `compilation.sampled_history` in the inspect report says which applies.

With `affine_support`, the complete weight of a draw is the noise weight times the history weight;
`weights.ess` includes both factors. A history whose proposal lands on an interference zero
contributes zero weight and stays in the averages.

## Weight diagnostics

By default, a CPU run checks the weights of its first 1,024 draws, or every draw in a shorter run.
All draws count toward your estimates and standard errors, including draws with zero acceptance.
For example, this run uses 10,000 draws in total and checks the weights of the first 500.

```python
from magna import run

checked = run("physical.magna", task="task.json", shots=10_000, weight_diagnostics_shots=500)
print(checked["completed"])             # 10000 on success
print(checked["weights"]["completed"])  # 500 on success
```

Use `--weight-diagnostics-shots 500` with `magna run` for the same setting.
Choose a nonnegative integer. The limit applies to one call, even if you reuse a compiled circuit.

| What you need | Value |
|---|---|
| An early check of the weights | Omit the option or choose how many draws to check |
| Estimates and standard errors only | `0` |
| Weight statistics over the entire run, as in earlier versions | The same number as `shots` or more |

Once the checks end, magna can skip the likelihood calculation for draws with exactly zero acceptance.
It still applies every weight needed by the estimator.
The sampling probabilities and the decoder inputs stay the same.
With `affine_support`, fewer queries may be needed, so a run with a query or time limit may complete more draws.

Compare the effective sample size with the number of draws checked.
A low value suggests a few draws carry much of the weight.
Even a high value and a small standard error can miss rare failures that have yet to appear.
See [reading the results](results.md#weights-and-efficiency) for the fields to check.

### Kappa and progress

```sh
magna run physical.magna --task task.json --shots 10000 --progress-every 1000
```

While diagnostics are active, progress lines include *kappa*.
It estimates how much variance the conditional error has under `affine_support` relative to
`exact_marginal` with the same noise proposal.
A kappa of 3 suggests that `affine_support` needs about three times as many draws for the same precision.
The time per draw can differ too.

Once diagnostics finish, `efficiency.kappa` keeps its value and progress reports continue without kappa.
If the checked draws give no acceptance, too few observations or no residual variance,
kappa is `null`. See `efficiency.status` for the reason.

### Pilot comparison

To decide between the two history samplers before a long run:

```sh
magna compare-samplers physical.magna --task task.json --pilot-shots 256 --seed 7 --output pilot.json
```

```python
from magna import compare_samplers

pilot = compare_samplers("physical.magna", task="task.json", pilot_shots=256, seed=7)
print(pilot["gamma"], pilot["recommended_sampler"])
```

The pilot collects diagnostics on every draw of both methods, using seeds `seed` and `seed + 1`.
The reported times include that work. A production run with fewer diagnostic draws may have different costs.
Gamma is kappa times the affine-support time per draw divided by the exact-marginal time per draw;
above one it favours `exact_marginal`.
The recommendation is advice only. The next production run uses whatever you configure.
Both pilot results, including their preparation cost and resource summaries, are kept under `pilots`.
A failed pilot reports `status: "failed"`; an inconclusive one `status: "inconclusive"`.

## Seeds and reproducibility

The same package version and seed reproduce faults, histories and decoder calls exactly.
Changing the version can change the seeded stream even when the physical distribution is unchanged,
so compare versions through estimates and uncertainties, not individual draws.
