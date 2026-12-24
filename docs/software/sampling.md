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
`weights.ess` reports `(sum w)^2 / sum(w^2)` over the draws covered by [weight diagnostics](#weight-diagnostics).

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
| `affine_support` (default) | Proposes reports from affine supports that cover every possible history, then evaluates their masses exactly | Physical history probability divided by proposal probability |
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

### Postselection and decoder calls

On the CPU, `run` with `affine_support` can use the joint distribution of selection flags and decoder inputs.
This applies to postselected tasks with external decoders, no requested records, no guarded noise and no recovery.
An open flag can cost more to compile than a fixed flag.
Preparation keeps fixed flags when the open decomposition exceeds its phase budget
or when feedback moves later reports and the fixed network already requires a multi-term projection.

The sampler tests necessary linear constraints before drawing reports and after decisions.
Each unresolved decision can take either value.
If a callback needs no new measurement bit, the current implementation keeps the full callback schedule.
Once the remaining decisions cannot change the joint distribution, it can also condition
the support of the next unresolved report on the flags and earlier reports.
The support accounts for phase cancellation within each stabilizer term.
Cancellations between terms can still give zero mass at final evaluation.

When selection strictly shrinks the affine support, the sampler chooses the smaller support
or its complement with equal probability, then draws uniformly within that set.
This keeps the unselected history weight defined on both sets.
When no accepted completion exists, the draw contributes zero to accepted quantities.
Its weight uses the physical mass and proposal probability of the prefix actually sampled,
summing over the unused suffix. The original noise likelihood ratio is unchanged.

The proposal can change the number of decoder calls and the seeded stream compared with earlier versions.
Changing the diagnostic window leaves the proposal and skipped calls unchanged.
Individual `CompiledCircuit.sample` calls still execute the complete history.
Exact enumeration, `exact_marginal`, explicit record requests and CUDA sampling keep their unselected proposals.

## Weight diagnostics

Importance sampling and the `affine_support` history sampler give each draw a weight.
If a few draws carry most of the total weight, the estimates and their standard errors can be unreliable.
Weight diagnostics help you notice this early, so you can change the proposal before a long run.

`magna run` prints them to standard error once it has enough draws:

```text
Weight diagnostics completed (1,024 of 2,000 shots)
  Mean weight     1.00473
  Weight ESS      927.8 / 1,024 (90.6%)
  Zero weights    0 / 1,024 (0.0%)
  Kappa           1
```

| Line | How to read it |
|---|---|
| Mean weight | Its expected value is 1. If it is far from 1, try a longer pilot or, with importance sampling, a `proposal_scale` closer to 1. |
| Weight ESS | Effective sample size: how evenly the weight is spread over the draws. A small percentage means a few draws carry most of it. |
| Zero weights | Draws whose weight is exactly zero. They stay in the averages. A draw rejected by postselection can still have a positive weight. |
| Kappa | With `affine_support`, compares it with `exact_marginal`; see [kappa](#kappa-and-progress). `N/A` comes with the reason. |

If your run uses physical sampling and samples no measurement bits, every weight is 1 and you can ignore this summary.
Do not choose a proposal by its ESS alone. For rare failures, a proposal with a lower ESS can give a much smaller standard error,
so compare the standard error of your target quantity at equal computation time.
A high ESS does not guarantee a precise result either: a rare failure that no draw has hit yet leaves no trace in the weights.

### Choosing how many draws to cover

By default the diagnostics cover the first 1,024 draws, or every draw of a shorter run.
Covering more draws can make a run slower, most of all when importance sampling rejects many draws,
because magna must then compute the weight of rejected draws too.

| What you need | `weight_diagnostics_shots` |
|---|---|
| An early look at the weights | Leave it out, or give a number of draws |
| Only estimates and standard errors | `0` |
| Weight statistics for the whole run | The same number as `shots` |

These draws are part of the run, not extra ones.
This run makes 10,000 draws, all of which count toward the estimates and standard errors,
and computes weight diagnostics from the first 500:

```python
from magna import run

checked = run("physical.magna", task="task.json", shots=10_000, weight_diagnostics_shots=500)
print(checked["completed"])             # 10000 on success
print(checked["weights"]["completed"])  # 500 on success
```

On the command line, use `--weight-diagnostics-shots 500`.
In Python, `run` prints no summary; read the same numbers from the [result](results.md#weights-and-efficiency).
The [CUDA sampler](cuda.md) does not report weight diagnostics.

The setting does not change which faults and measurement bits are drawn.
With `affine_support` it can change the number of queries, so a run that stops at a query or time limit
may complete more draws with fewer diagnostics.

### Kappa and progress

```sh
magna run physical.magna --task task.json --shots 10000 --progress-every 1000
```

For a run with `affine_support`, *kappa* estimates the variance of its conditional error estimate divided by
the variance `exact_marginal` would give with the same noise proposal.
A kappa of 3 means `affine_support` needs about three times as many draws for the same precision.
The time per draw can differ too; the pilot below takes both into account.
Kappa is an estimate from the draws covered by weight diagnostics, not a bound.
With `exact_marginal`, or when a run samples no measurement bits, kappa is 1 whenever it can be computed
and says nothing about which sampler is better.

Progress lines show kappa while weight diagnostics are being collected.
Later lines show only the draw count and the history sampler.
The result keeps the last value in `efficiency.kappa`.
When kappa cannot be computed it is `null`, and `efficiency.status` gives the reason:

| `efficiency.status` | Reason |
|---|---|
| `no_error_metric` | The task defines no error |
| `insufficient_samples` | Fewer than two draws were covered |
| `zero_acceptance` | None of the covered draws was accepted |
| `zero_residual_variance` | All accepted draws had the same conditional error, for example because none contained a harmful fault |
| `diagnostic_range_exceeded` | A value needed to compute or report kappa is outside the supported numerical range |
| `disabled` | Weight diagnostics are turned off |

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

The pilot runs the requested number of draws with each method, using seeds `seed` and `seed + 1`.
Weight diagnostics cover every pilot draw and count toward the reported times,
so a production run with the default setting can be faster per draw.
Gamma is kappa times the affine-support time per draw divided by the exact-marginal time per draw;
above one it favours `exact_marginal`.
The recommendation is advice only. The next production run uses whatever you configure.
Both pilot results, including their preparation cost and resource summaries, are kept under `pilots`.
A failed pilot reports `status: "failed"`; an inconclusive one `status: "inconclusive"`.

## Seeds and reproducibility

The same package version and seed reproduce faults, histories and decoder calls exactly.
Changing the version can change the seeded stream even when the physical distribution is unchanged,
so compare versions through estimates and uncertainties, not individual draws.
