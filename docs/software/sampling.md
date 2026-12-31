# Sampling methods

A run draws random faults, and for tasks with external decoders also draws the
measurement bits those decoders read. Two independent choices control these draws:
the *noise proposal* (physical or importance) and the *history sampler*
(`affine_support` or `exact_marginal`). Everything else in a draw is exact.

The experimental [CUDA sampler](cuda.md) runs physical and importance sampling of supported tasks on an NVIDIA GPU.

## Drawing faults

For CPU `run`, pass `options={"noise_sampler": "auto"}` (the default), `"scan"` or `"skip"`.
`scan` checks every site. `skip` jumps between faults.
`auto` considers how many sparse sites there are and how much work it takes to choose the fault at each hit.
At the same overall error rate, unequal probabilities for the different faults can favor scanning.
The first CPU `run` builds any tables needed for skipping. Later runs on the same compiled circuit reuse them.
With many distinct probabilities, the tables can increase first-run time and memory use.
For a short run on such a circuit, `scan` avoids this setup.
All three use the same noise distribution. Changing the method can change results for a fixed seed.

Circuits with guarded noise always use the scan.
This option does not affect individual `sample` calls, enumeration or CUDA.

## Integrating fault-free draws

For CPU estimates of acceptance and error, you can compute the contribution of draws
with no physical fault once per run. This can save decoder and query work.
It can also reduce the standard error when an importance proposal makes those draws rare
and gives them large weights.

Pass `options={"integrate_fault_free": True}` to `run` to enable this estimator.
The default is off. For a compiled circuit, set the option in `compile_circuit`.
It works with physical and importance sampling and both history samplers.
It does not change individual `sample` calls, exact enumeration or CUDA sampling.

The sampler sums the possible decoder histories for the fault-free circuit
and weights the accepted and joint error masses by the physical probability of no fault.
It still draws noise for every shot. A fault-free draw now contributes zero to the sampled part
and counts toward the number of draws. Faults that cancel or have no visible effect
keep their usual contributions, as do all other draws with faults.
The two exact contributions are added to the sampled means before computing conditional error.
Standard errors use the variation and covariance of the sampled part.

Compare time at the precision you need for each estimate.
For example, when every draw is accepted under physical sampling, ordinary acceptance is exactly one.
With this option, the fraction of draws with faults can fluctuate,
so the acceptance estimate can have nonzero standard error and even exceed one.

Runs with guarded noise, requested `sample_records` or extra Pauli `observables`
use ordinary sampling. The same applies when a fault is certain,
the exact probability product exceeds the internal size budget,
or enumeration would exceed 64 histories or 64 unresolved bits in one request.
Setup work counts toward the run's time and query limits, even when enumeration falls back.
Reaching a run limit or a decoder failure still stops the run.

The [diagnostic prefix](#weight-diagnostics) uses the original draw weights and histories.
It can save less time because fault-free rows still need their diagnostics.
Outside that prefix, batch decoders can skip fault-free rows.
The scalar sampler keeps the observations needed to preserve the random stream.
Enabling the option can change fixed-seed estimates, standard errors and query counts.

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
| `affine_support` (default) | Proposes a history uniformly from a linear family known to contain every possible history, then evaluates that history exactly | Physical history probability divided by proposal probability |
| `exact_marginal` | Draws each needed bit from its exact conditional probability | None |

The affine-support method avoids a conditional marginal query for every sampled bit, at the price
of a reweighting that adds variance. The faster choice at a given precision depends on the task.
Without fault-free integration, kappa and the pilot below help compare the methods.
Select with `--history-sampler exact_marginal` or `options={"history_sampler": "exact_marginal"}`.
The runner never switches methods on its own.
Tasks whose feedback is all affine and that request no records sample only faults,
and this setting has no effect; `compilation.sampled_history` in the inspect report says which applies.

With `affine_support`, the complete weight of a draw is the noise weight times the history weight;
`weights.ess` includes both factors. A history whose proposal lands on an interference zero
contributes zero weight and stays in the averages.

## Draws stopped early

The faults and reported flips of a draw can already contradict a `POSTSELECT` condition.
On the CPU, `run` can then end the draw early.
The draw counts toward `shots` and stays in the averages with zero accepted mass and zero error mass.
The same checks apply with or without a [terminal recovery](tasks.md#add-a-terminal-recovery).
What is skipped depends on whether the task samples measurement bits.

### Tasks that sample no measurement bits

A task with no external decoders, no [conditional error channels](noise.md#conditional-error-channels)
and no `sample_records` samples only faults; its inspect report shows `compilation.sampled_history` as `false`.
If the physical circuit has a `POSTSELECT` condition,
`run` tests each draw right after drawing its faults and does not evaluate a draw that fails the test.

What this means for your run:

- **Estimates, standard errors and weight diagnostics** are the same as without the test.
  A stopped draw would have been evaluated to zero accepted mass, and it keeps its noise weight.
- **Resources**: the prepared networks and their [representation ranks](architecture/compiler.md#reading-the-inspect-report) stay the same.
  A stopped draw counts no evaluation, so `resources.queries` can be lower
  and a run limited by `max_queries` can complete more draws.
- **Run time** falls most when postselection rejects many draws.
  Preparing the [table of fault effects](architecture/compiler.md#projecting-faults-onto-queries)
  can increase compilation time. All runs of the same compiled task reuse it.

The test does not find every rejected draw. A draw can pass it and still have zero acceptance,
for example because of quantum interference; `run` then evaluates it as usual.

`CompiledCircuit.sample`, [exact enumeration](enumeration.md) and the [CUDA sampler](cuda.md) do not apply this test.
[Compilation and sampling](architecture/compiler.md#stopping-a-draw-early) explains how the test works.

### Skipped decoder calls

Faults, reported flips and earlier decisions can contradict a `POSTSELECT` condition
whatever the remaining decoders return.
With `affine_support`, CPU `run` treats the physical circuit and recovery as one sequence of decoder calls.
It tests each condition as soon as the relevant faults and decisions are known.
A failed check ends the draw immediately. The remaining calls and history proposals consume no randomness.
For example, the last decoder decision in the physical circuit can rule out postselection
before the first recovery decoder runs.

It does this for tasks that meet all of these conditions:

- The physical circuit has a `POSTSELECT` condition.
- The physical circuit or recovery has at least one external decoder.
- Every external decoder call reads at least one measurement bit that the bits read by earlier calls do not determine.
- The task requests no `sample_records`.
- The circuit has no [conditional error channels](noise.md#conditional-error-channels).

What this means for your run:

- **Estimates** of acceptance and joint error remain unbiased. Skipped draws count toward `shots` and stay in the averages with zero accepted mass.
  The conditional error is a ratio of these two, so it can be biased at finite sample sizes, with or without skipped calls.
- **Fixed seeds** reproduce a [run with the same settings](#seeds-and-reproducibility).
  After a skipped proposal, later faults, histories and estimates can differ from repeated
  `CompiledCircuit.sample` calls with the same initial seed.
- **Resources**: the prepared networks and their [representation ranks](architecture/compiler.md#reading-the-inspect-report) stay the same.
  The number of evaluations during the run, `resources.queries`, can be lower.
- **Run time** falls most when many draws are stopped and the decoders are slow. When few are stopped, expect about the same time.
- **Weight diagnostics** count only the part of a stopped draw that was sampled,
  so the mean weight and effective sample size can differ from a run that makes every call.
- **Your decoder** may run in only some of the draws. Do not use it to count draws or to log every history.
  A skipped call cannot report an error.

The check does not find every rejected draw. A draw can make all its calls
and still have zero acceptance, for example because of quantum interference.

If you need every call, do one of the following:

- add a measurement record to `sample_records`;
- select `exact_marginal`;
- draw one at a time with `CompiledCircuit.sample`.

[Exact enumeration](enumeration.md) and the [CUDA sampler](cuda.md) do not skip decoder calls this way.
[Compilation and sampling](architecture/compiler.md#stopping-a-draw-early) explains how the check works.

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

Kappa describes the draws **before** [fault-free integration](#integrating-fault-free-draws).
It cannot predict the relative precision of the integrated estimates.

For ordinary sampling with `affine_support`, *kappa* estimates the variance of its conditional error estimate divided by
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
With `integrate_fault_free` enabled, successful pilots report `inconclusive` with reason `integrate_fault_free`.
Both timings and the original diagnostics remain available, but gamma and the recommendation are null.
The recommendation is advice only. The next production run uses whatever you configure.
Both pilot results, including their preparation cost and resource summaries, are kept under `pilots`.
A failed pilot reports `status: "failed"`; an inconclusive one `status: "inconclusive"`.

## Seeds and reproducibility

For deterministic decoders, use the same package version, API, configuration and seed
to reproduce faults, sampled histories and decoder decisions for the same completed draws.
Changing the internal batch size or progress interval can regroup callback rows
while preserving each draw's results in a completed CPU `run`.

When skipping faults, the CPU sampler groups consecutive draws into fixed blocks of 64.
It uses a separate Philox stream per block and keeps unused rows across progress reports.
A short final block uses only the requested rows.

Eligible [batch decoder](controllers.md#batch-decoders) runs use the first 64 bits
from Python's seeded random generator as the key for a Philox stream indexed by draw.
Skipping a proposal leaves later draws in their own streams.
Switching between scalar and batch bindings can therefore change a fixed-seed estimate.

On the scalar path, a stopped draw leaves unused random numbers for the next draw.
An individual `CompiledCircuit.sample` call follows the full history, so its next draw can start at a different point.
Versions can also consume randomness differently.
Compare acceptance and joint error across versions or APIs using their estimates and standard errors.
