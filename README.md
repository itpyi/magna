> [!IMPORTANT]
> The official magna repository has moved to [Qosmos-Technology/magna](https://github.com/Qosmos-Technology/magna).
> This is itpyi's personal development fork.

# magna: Magic-state-factory Assessment via Global Network Algebra

*Copia magiarum quam simulare possumus **magna** est!*

magna simulates noisy magic-state factories (distillation, cultivation, code switching,
memories with decoders) and reports their acceptance rate, logical error rate and output fidelity.

- **Real non-Clifford gates at Clifford-like cost.** Circuits keep their actual `T`, `CS`, `CCZ`
  and `CCX` gates, the third level of the Clifford hierarchy, instead of replacing them with Clifford gates.
  The examples include 308-to-100 Bravyi–Haah distillation and distance-5 cultivation
  on colour codes and RP² surface codes.
- **Postselection, feedforward and decoders in the loop.** Postselect on detectors,
  compute corrections from mid-circuit measurements, including conditional `S` and `Z`,
  and call a decoder in the middle of the circuit whose decision steers what comes next.
- **Stim-style circuits, your own decoder.** Circuit files follow Stim's format, with classical
  control registers and decoder calls added. A decoder is a plain Python function that reads
  detectors, so existing decoders such as PyMatching plug in with a few lines of wrapper code.
- **Exact results for every draw.** For each set of faults drawn from the error model,
  the acceptance and fidelity are computed exactly, so the only statistical error
  comes from sampling the faults. Choose physical sampling,
  importance sampling for rare errors, or exact enumeration of low-weight faults.

## Install and run

magna needs Python 3.11 or newer and a C++17 compiler, because installation builds a native extension;
the [installation guide](docs/software/install.md) lists the details.
The commands below clone the repository and install its `main` branch,
which already includes the changes listed under [Unreleased](CHANGELOG.md#unreleased),
such as faster sampling, before they appear in a release. Experimental features may still change.
To install a tagged release instead, see [Install a released version](docs/software/install.md#install-a-released-version).

```sh
git clone https://github.com/Qosmos-Technology/magna.git
cd magna
python -m pip install .
magna run tests/fixtures/basic/t_interference.magna --task tests/fixtures/basic/t_interference.task.json
python scripts/run_task.py examples/bh2-T --shots 1024 --output bh2.json
```

`magna run` reports the exact acceptance `(2 + sqrt(2)) / 4` of a one-qubit `H T H` circuit.
The last command runs 14-to-2 Bravyi–Haah magic-state distillation and reports the joint
infidelity of the two accepted output states against two ideal T states.
Every directory in `examples/` is a complete task (circuit, target, configuration, decoder code)
from the accompanying paper that `scripts/run_task.py` runs through the public interface;
copy a directory and the runner next to an installed simulator to run it anywhere.
The TQD tasks call their authors' decoder, which is not distributed here;
`python scripts/fetch_author_decoder.py` downloads it at the pinned commit and checks its hashes.

An experimental [CUDA backend](docs/software/cuda.md) runs physical and importance sampling of supported tasks on an NVIDIA GPU.

## Documentation

[User manual](https://qosmos-technology.github.io/magna/)

- [Overview](docs/software/index.md), [installation](docs/software/install.md) and [tutorial](docs/software/getting-started.md)
- [Concepts](docs/software/concepts.md): what is exact, what is sampled, and how results are defined
- User guide: [circuit files](docs/software/circuit-format.md), [error model](docs/software/noise.md),
  [classical feedback and decoders](docs/software/controllers.md), [tasks and targets](docs/software/tasks.md),
  [results](docs/software/results.md), [sampling methods](docs/software/sampling.md), [exact enumeration](docs/software/enumeration.md)
- Reference: [command line](docs/software/cli.md), [Python API](docs/software/api.md),
  [resource options](docs/software/options.md), [schemas](docs/software/schemas.md)
- [Examples](docs/software/examples.md): RP² cultivation, magic-state distillation, TQD memory, and the full task list
- [How it works](docs/software/architecture/index.md): the pipeline and the repository map

## Develop

```sh
./scripts/python.sh scripts/build_native_core.py
./scripts/python.sh scripts/project_checks.py --suite current
./scripts/python.sh scripts/project_docs.py check
```

The package source is in `core/magna` (Python interface plus the C++ kernel in `native/`),
tests in `tests/core`, tutorial fixtures in `tests/fixtures`.
[CONTRIBUTING.md](CONTRIBUTING.md) explains how to propose a change,
and [CHANGELOG.md](CHANGELOG.md) lists the changes in each release.

## Citing magna

If you use magna in your research, please cite the paper that introduces it:

Yifei Wang and Yingfei Gu, *Magna: simulating magic state factories as cheaply as Clifford circuits*,
[arXiv:2610.22315](https://arxiv.org/abs/2610.22315) (2026).

```bibtex
@misc{wang2026magna,
  title         = {{Magna}: simulating magic state factories as cheaply as {Clifford} circuits},
  author        = {Wang, Yifei and Gu, Yingfei},
  year          = {2026},
  eprint        = {2610.22315},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph},
  url           = {https://arxiv.org/abs/2610.22315},
}
```

To make your results reproducible, also state the magna version you used (`magna --version`).
If you installed from `main`, give the commit as well (`git rev-parse HEAD` in your clone at installation time),
because the version number stays at the last release until the next one is published.

## Papers using magna

We are glad to add papers that use magna to this list.
A maintainer may contact you to ask for your approval before adding your paper,
or you are welcome to open an issue with the reference yourself.

- Cheng-Cheng Yu, Zi-Han Chen, Ming-Cheng Chen and Chen Zhao,
  *Efficient and Addressable Magic State Cultivation on High-Rate Codes*,
  [arXiv:2612.05984](https://arxiv.org/abs/2612.05984) (2026).
  magna samples the paper's gigaquop route, whose global double check applies T gates on a bicycle chain code.

## Related software

- [rmagna](https://github.com/nzy1997/rust-qec/tree/master/rmagna), in the
  [RustQEC](https://github.com/nzy1997/rust-qec) workspace, is a Rust implementation of magna
  maintained separately by the RustQEC authors.

## License

magna is distributed under the [Mozilla Public License 2.0](LICENSE).
Some example circuits and decoder code come from other projects under the MIT and Apache 2.0 licenses;
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists them with their licenses.
