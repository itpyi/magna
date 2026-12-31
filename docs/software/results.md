# Running and reading results

`magna run` and `run(...)` in Python return one JSON-compatible result object.
This page explains how to read it. The full field list is in the [schema reference](schemas.md#result-schema).

## Check the status first

```python
result = run("physical.magna", task="task.json", shots=1000, seed=7)
assert result["status"] == "complete", result["failures"]
```

| Field | Meaning |
|---|---|
| `status` | `complete`, or `failed` when preparation or any draw failed |
| `requested`, `completed`, `failed`, `not_attempted` | Shot accounting |
| `failures` | A list of `{phase, shot, type, message}` entries; `phase` is `preparation` or `sampling`, and `type` is the exception name, such as `ResourceLimit` for an exceeded [resource option](options.md) |

When a run fails part way, the main `estimates` are set to `null` and the provisional
aggregates move to `partial_statistics`. Do not use partial statistics as if they were complete.
A preparation failure (resource budget exceeded during compilation) reports `completed` 0,
`failed` 0 and every shot as `not_attempted`; the reason is the `preparation` entry in `failures`.

## Read the estimates

```json
"estimates": {"acceptance": 0.9921, "error": 0.00098, "conditional_error": 0.000988, "moments": []},
"standard_errors": {"acceptance": 0.0028, "error": 0.00031, "conditional_error": 0.00031, "moments": []}
```

| Estimate | Meaning |
|---|---|
| `acceptance` | Mean accepted mass: the probability that a run is accepted |
| `error` | Mean joint accepted-and-wrong mass |
| `conditional_error` | `error / acceptance`: the logical error rate of accepted runs; with an ideal target, the infidelity |
| `moments` | Accepted joint Pauli moments for the task's `observables`, not divided by acceptance |

Acceptance and error are means of exact per-draw contributions, each weighted by its
importance weight when a proposal is used. The conditional error is the ratio of the two aggregates,
not the mean of per-draw ratios. Its standard error uses the paired delta method.
`conditional_error` is `null` when the aggregate acceptance is zero.

With [fault-free integration](sampling.md#integrating-fault-free-draws), the means include
the exact fault-free contribution once, including in a nonempty partial result.
Weight diagnostics describe the original proposal over the diagnostic prefix.
In particular, `efficiency.kappa` compares the two history samplers before fault-free integration.
Use the reported standard errors to judge the precision of the integrated estimates.

Standard errors describe variation over the sampled faults and decoder inputs.
A task with no error channels, no external decoder and no requested records has zero standard error.
With fewer than two completed draws, standard errors are `null`.

## Very small and very large values

Every estimate has a scientific twin, `estimates_scientific` and `standard_errors_scientific`,
in which each number is `{"mantissa": m, "exponent2": e}` meaning `m * 2**e`.
These fields preserve values below or above the range of ordinary doubles.
If an ordinary field would underflow or overflow, it is `null` and its name is listed in
`numerics.underflow_fields` or `numerics.overflow_fields`; read its scientific twin instead.
A run accumulates its statistics as draws complete and keeps no per-draw data,
so its memory does not grow with the number of shots. For exact per-draw values,
draw them one at a time with `CompiledCircuit.sample`.

Read rare-event results from the scientific fields, and do not treat `null` as zero:
`null` means out of range or undefined, never an exact zero.

## Weights and efficiency

These fields come from [weight diagnostics](sampling.md#weight-diagnostics),
which by default cover only the first 1,024 draws. The estimates always use every completed draw.
A successful 10,000-shot run therefore reports `completed` 10000,
but `weights.completed` and `efficiency.completed` 1024.
To cover the whole run, set `weight_diagnostics_shots` to the number of shots.
With 0, both counts are zero, the measurements are `null` and `efficiency.status` is `"disabled"`.

| Field | Meaning |
|---|---|
| `weights.mean` | Mean importance weight (1 under physical sampling with integrated histories) |
| `weights.ess` | Effective sample size `(sum w)^2 / sum(w^2)` of the weights alone |
| `efficiency.zero_weights` | Number of covered draws with zero weight. A draw rejected by postselection can still have positive weight. |
| `efficiency.kappa` | Estimated conditional-error variance ratio for `affine_support` relative to `exact_marginal` under the same noise proposal, before fault-free integration. For `exact_marginal` the value is 1. If unavailable, the value is `null` and `efficiency.status` gives the [reason](sampling.md#kappa-and-progress). |
| `history_sampler` | The configured history sampler, `affine_support` (default) or `exact_marginal`. It is reported for every run, but it draws bits only when `resources.compilation.sampled_history` is true |

The expected mean weight is one. A `weights.ess` far below `weights.completed` means a few draws carry most of the weight.
Neither value measures the precision of the error estimate: a useful proposal for rare errors can have a low ESS,
and a run with a high ESS can miss rare errors altogether.
Judge precision by the standard error of the quantity you care about.
[Sampling methods](sampling.md) explains kappa and the choice of history sampler.

## Provenance and cost

| Group | Fields |
|---|---|
| Identity | `schema_version`, `software_version`, `fingerprints` of circuit, task, controllers, options, sampling, ideal state and recovery |
| Execution | `route` (`linear` or `nonlinear`), `method`, `seed`, `sampling` configuration, `evaluation` (output mapping, target and recovery identity, metric convention) |
| Timing | `timings.compile_seconds`, `preparation_seconds` (reference compilation), `sampling_seconds` (the draw loop), `query_seconds`, `decoder_seconds`, `support_seconds` |
| Resources | `resources.compilation` with the prepared query families and `resource_summary`, and the configured `limits` |

Report preparation and sampling time separately; preparation is paid once per task.
When `run` receives a compiled circuit, `timings.total_seconds`, `query_seconds`, `decoder_seconds`
and the `resources` counters cover only that call, while `preparation_seconds` is the compiled circuit's
one-time preparation.

## Inspect before running

`magna inspect` (or `compile_circuit(...).inspect()`) returns the parsed circuit,
the task, the route, the decoder bindings with their record dependencies, and the
`compilation` report with its resource summary. Use it to confirm that a task is what you
intended and to see its resource requirement before committing to a long run.
`compilation.sampled_history` tells you whether any measurement bits will be sampled
(external decoders, guarded error channels or `sample_records`), and `compilation.conditional_noise`
whether guarded channels are present.

## Progress reports

```sh
magna run physical.magna --task task.json --shots 10000 --progress-every 1000
```

Progress lines go to standard error, so standard output keeps only the summary, or the JSON with `--json`.
Here the first line, at draw 1,000, includes kappa and is followed by a reminder of what a high kappa means.
The weight diagnostics summary appears at draw 1,024. Later lines show only the draw count and the history sampler.
In Python pass `progress_every=1000` to `run`. It prints the progress lines but not the summary.
