# Compilation and sampling

This page explains what `compile_circuit` prepares, what one draw does with it,
what the `inspect` report means, and how the compiler handles rotation axes
that do not commute. It assumes the [overview](index.md).

## What preparation builds

```python
from random import Random
from magna import compile_circuit, parse_circuit

circuit = parse_circuit("H 0\nT 0\nH 0\nM(1/10) 0\nCX rec[-1] 1\n")
compiled = compile_circuit(circuit, task={"outputs": [1]}, ideal_state=parse_circuit(""))
report = compiled.inspect()["compilation"]
assert report["status"] == "complete"
assert compiled.queries == 0
rng = Random(7)
draws = [compiled.sample(rng) for _ in range(10)]
```

`compile_circuit` writes the whole circuit, for its fixed input, as one amplitude,
eliminates everything Clifford and every measurement that nothing reads, and expands
the remaining non-Clifford phase into a stabilizer decomposition.
It does this once for each *reference network* the task needs:

| Reference network | When it is prepared | What it computes |
|---|---|---|
| Acceptance | always | The mass of the acceptance event, with the output traced out |
| Fidelity | with an ideal target | The overlap of the accepted output with the target, after recovery |
| Sampling | with external decoders, guarded error channels or `sample_records` | The distribution of the measurement bits that must be sampled, with selection and output traced |

The physical circuit and the terminal recovery are compiled together as one network.
Preparation draws no randomness and calls no decoder.

## What a draw does

Each `sample(rng)` call:

1. draws faults and report flips from the declared error model, or from the importance proposal;
2. walks the circuit in causal order and, at each external decoder call, samples the reported
   bits that decoder reads from the sampling network, given the faults and the decisions so far;
3. calls the decoder and records its decision;
4. applies all faults and decisions to the acceptance and fidelity networks as Pauli updates;
5. contracts those networks to the draw's exact acceptance and error masses.

Faults and decisions change the Pauli assignment of a prepared network, never its structure,
so the decompositions built during preparation are reused by every draw.
When no measurement bits are sampled, a draw's masses depend only on these Pauli assignments.
A compiled task then keeps the masses of evaluated draws, up to about 16 MiB,
and a later draw with the same assignments reuses them instead of contracting the networks again.
A reused draw counts the same queries as its evaluation did, so `max_queries` and the reported
query count do not depend on what the task has kept.
Exact enumeration runs the same steps for every low-weight fault pattern and every decoder
history it can reach, and sums the masses instead of averaging them.
Both keep draws with zero acceptance, and both use the same target overlap.

## Projecting faults onto queries

For eligible CPU tasks, `compile_circuit` prepares the fault map, the input indices of all three networks
and the schedule of postselection checks before returning.
The first and subsequent calls to `run` reuse these data. A new seed or query budget requires no recompilation.
For example, an X just before a T gate and an X just after it can give the same output Pauli.
Only the first reverses the rotation. Keeping the output Pauli alone would lose that distinction.

**Draw physical errors.** Each noise site still chooses at most one alternative from its original
distribution or the importance proposal. The sampler accounts for the likelihood of that choice
even when it changes no network input.

**Update shared symbols.** A symbol is a bit that tells a network whether to flip one of its inputs.
The compiler records which rotation signs, phase corrections, boundary shifts and observable signs
each fault, readout flip and external decision changes. It includes the target's own transport.
Inputs that respond identically to every column and have the same fixed offset share one bit.
Identically zero inputs need no bit.

Each draw starts with the fixed offset. As the sampler chooses faults, it XORs their masks into the shared bits.
A two-qubit Pauli channel combines four X and Z masks to cover its 15 alternatives.
Explicit correlated alternatives can each have their own mask.
Equal masks share storage, even across sites with different probabilities.

**Read the symbols.** The networks read the shared bits by index in their own query order.
The sampling network updates only the affected rotations and closed labels when the assignment changes.
The sector and the reported history remain separate. Each decoder sees only its declared inputs.
Its returned decisions toggle the corresponding symbols before the next query.
The acceptance and fidelity networks evaluate the exact masses.
Without sampled histories, identical assignments can reuse cached masses, including the target overlap.

The table stores packed words, using indexed nonzero words when that costs less.
Preparation budgets the masks, site descriptors, reader indices and checks against
[`max_table_bytes`](../options.md#options). If preparation would exceed the allowance,
the sampler keeps the original frame transport and checks postselection on the frame.

This table is used for noisy tasks without sampled histories and for noisy `affine_support` tasks with decoders.
When a task includes a terminal recovery, its decision columns follow those of the physical circuit.
The two files can use the same register numbers without sharing decisions.
Guarded channels, requested records and sampled histories with `exact_marginal`
use the original frame transport, as do individual `sample` calls, enumeration and CUDA.
Building the table costs time and memory, so a short run can take longer.

## Stopping a draw early

On the CPU, `run` can end a draw before any network evaluation, even on tasks without decoders.
It can also end a draw immediately after any decoder call, including the last one.
[Draws stopped early](../sampling.md#draws-stopped-early) lists the tasks this applies to.

The check changes nothing in the reference networks.
Postselection stays fixed while the acceptance and fidelity networks are eliminated,
because leaving those bits open can keep more phase coordinates and increase the number of stabilizer terms.
Decoder inputs still come from the sampling network, with the same proposal.

Preparation derives the check from the acceptance network it has already built:

1. It reads the linear equation that each postselection bit satisfies.
2. It treats every path variable and every decision not yet made as unknown, and eliminates them over GF(2).
3. What remains are parity conditions on the faults, reported flips and decisions made so far.
   Each condition is assigned to the first point in the draw where it no longer involves an unknown.

These checks are linear combinations of the acceptance event shifts.
Two checks with the same fault dependence can still have different expected values or become available at different times.
The sampler tests conditions due at the same point together, one packed word at a time.
It can test the initial conditions immediately after drawing the faults.
It then follows one compiled sequence of decoder calls across both files,
testing newly available conditions after each decision.
For example, a decision from the last physical decoder may enable a check before the first recovery call.
Recovery decisions cannot change an earlier `POSTSELECT` flag, so their columns contribute nothing to that check.
A decision that changes a later rotation can leave an earlier check independent of that decision.
If a check fails, no measurement history or later decision can satisfy postselection.
The draw ends with zero acceptance and joint error contributions.
Once the query budget is exhausted, a decoder can still run if its decision could establish a rejection
that costs no queries. A requested weight diagnostic can itself require a query for the sampled prefix.
The conditions are necessary but not sufficient: they do not see a history whose amplitudes cancel.
Such a draw continues, and the acceptance network gives it zero mass.

The weight of a stopped draw is its noise weight times a history factor.
That factor is the probability of the sampled part of the history, before postselection, divided by its proposal probability.
It is one if no history was sampled.

Skipped proposals consume no seeds, even when their support would depend on later feedback.
Subsequent draws can therefore differ from individual `sample` calls.
See [seeds and reproducibility](../sampling.md#seeds-and-reproducibility).

## Reading the inspect report

| Field | Meaning |
|---|---|
| `query_families` | The prepared reference networks, grouped by stage: `protocol` for the physical circuit (named `recovery` when the task has a terminal recovery, which is compiled together with it) and `target` for the fidelity network. Each entry names its `purpose` (`acceptance`, `fidelity`, `sampling`, or `sampling_capped` for the `affine_support` view of the sampling network), the number of phase coordinates left after elimination, its nonzero term count, the bound on its decomposition size, its preparation time, its `reference_outcomes` and which resource guarantees were established within the configured limits |
| `resource_summary` | The largest and summed decomposition bounds and the prepared arithmetic payload in bytes. `network_arithmetic_payload_bytes` includes `proposal_arithmetic_payload_bytes`, which covers the history proposal, caps, checks and any shared symbol table. These counts exclude allocation overhead and temporary workspace. |
| `compiler_diagnostics` | Per stage: rotation layer sizes, which layer was kept on shared coordinates, phase-copy ancillas, Clifford gate count and path variables (see below) |
| `sampled_history`, `conditional_noise` | Whether measurement bits are sampled, and whether guarded channels are present |
| `reference_scope`, `guarded_noise_coverage` | Fixed descriptions of how the prepared networks cover later queries and guarded error channels |
| `preparation_seconds` | Preparation time |

The term count is `reference_terms`. Table I of the accompanying paper lists it for each network as the *representation rank*.
The cost of evaluating a network grows with this number. When you compare two versions of a task or of magna,
compare it network by network, because a maximum over all networks can hide an increase in one of them.

An entry's `reference_outcomes` are the measurement outcomes at which that network was prepared;
other outcomes are reached by Pauli updates.

Two kinds of resource guarantee appear in the report. The *direct* guarantee says that a
network with the same reduced phase will reuse this decomposition; the *inherited* guarantee
says that any Pauli reassignment of the same compiled circuit will. Together they are why the
report does not change from draw to draw.

## Failures

| Situation | Behaviour |
|---|---|
| A budget is exceeded during preparation | `compile_circuit` raises `ResourceLimit`, naming the option, its value and the amount needed; `run` returns `status: "failed"`, a `preparation` failure entry and zero completed draws |
| A budget or the time limit is exceeded while sampling | The run stops; completed draws are kept as `partial_statistics` |
| Unsupported operation | An exception; there is no alternative algorithm |

`magna validate` checks the file and task without building decompositions;
`inspect` completes preparation and returns the report above.
Physical draws use the declared error model exactly; importance sampling changes only the proposal
and keeps the exact likelihood ratio. See [sampling methods](../sampling.md),
[exact enumeration](../enumeration.md) and [resource options](../options.md).

## Noncommuting rotation axes

After Clifford transport, every `T`, `CS` and `CCZ` rotation acts along some Pauli axis.
When all these axes commute, they share one set of phase coordinates.
When they do not, the compiler splits them into consecutive groups of mutually commuting axes,
keeps the largest group (the earliest wins a tie) on the shared coordinates, and gives each
rotation in the other groups a phase-copy ancilla. A `CCZ` counts as seven rotation slots.
When an ideal target is attached to an already compiled circuit, the target keeps the group
the circuit chose, so that the prepared decomposition is reused.

Before contraction, dependent phase observations are replaced by independent coordinates;
the metadata that ties each rotation to its original fault location is kept separately.
Pauli sign changes therefore reuse the same compiled support and only add Clifford phases.

The report lists, per stage, `layer_slots` (the group sizes), `reference_layer`
(the zero-based index of the kept group, or `-1` without rotations), `reference_layer_slots`,
`phase_ancillas`, `shared_phase_coordinates`, `clifford_gate_count` and `path_variables`.
The `linear` and `nonlinear` route labels describe classical feedback, not rotation commutation.

For example, the two `T` gates below have noncommuting transported axes, and the selected
measurement probability is still evaluated exactly:

```python
from random import Random
from magna import compile_circuit, parse_circuit

circuit = parse_circuit("H 0\nT 0\nH 0\nT 0\nH 0\nM 0\nDETECTOR rec[-1]\nPOSTSELECT det[0]\n")
compiled = compile_circuit(circuit, task={"outputs": []})
assert compiled.sample(Random(7))["acceptance"] == 0.75
```

There is no dedicated "noncommuting axes" error. A circuit that needs more phase-copy
ancillas than the budget allows fails at a resource limit, as described above;
`options={"max_terms": 0}` on this example demonstrates that failure.
This construction does not claim that the residual resource equals the output size for every circuit.
