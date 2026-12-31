# Changelog

Notable changes to magna, newest first.
[RELEASING.md](RELEASING.md#version-numbers) explains what the version numbers mean.

## Unreleased

### Added

- CPU runs can compute the fault-free contribution once to save work and improve precision on some tasks.
- CPU runs can call a batch decoder once per control site for several draws, including during recovery.

- The CUDA sampler runs tasks with decoder calls, using the default `affine_support` history sampler.
- An experimental `magna.cuda_multi.MultiGpuCudaSampler` divides a sampling run among several GPUs on one host.
- An experimental CUDA sampler, `magna.cuda_sampler.CudaSampler`, runs physical and importance sampling
  of supported tasks on an NVIDIA GPU. Install it with `pip install ".[cuda12]"`.
- The README explains how to cite magna.
- The README lists papers that use magna and related software.
- The README explains how to choose between `main` and a tagged release and how to cite the exact commit.

### Changed

- CPU `run` can skip long stretches without faults. This can change results for a fixed seed.
  Set `noise_sampler` to `scan` to keep the previous noise stream.
- CPU importance sampling can be faster when fault counts repeat across noise rates. You can tune or disable weight reuse.
- On the CPU, `run` can sample noisy circuits faster and complete more draws under `max_queries`.
  When a draw cannot pass postselection, `run` can skip network evaluations
  and remaining decoder calls, including those in terminal recovery.
  Compilation can take longer. Skipping a history proposal can change weight diagnostics
  and later draws for a fixed seed, including comparisons with individual `sample` calls.
- `run` and `magna run` now compute weight diagnostics for only the first 1,024 draws by default.
  `weight_diagnostics_shots` (Python) and `--weight-diagnostics-shots` (CLI) set this limit.
  Importance sampling can be faster when many draws are rejected.
- `magna run` prints a short summary of the weight diagnostics to standard error.
- `run` samples faster, most of all for tasks without decoder calls in which many draws have the same faults.
  A compiled task keeps up to about 16 MiB of evaluated draws for this.
- Exact enumeration is faster and uses less memory, most of all in large circuits
  whose noise channels share a few error rates.
- Python decoder functions are called with less overhead, so sampling with a fast decoder is faster.
- Each draw repeats less of the work fixed by the circuit, so sampling is faster,
  most of all when decoders read many measurement records.
- Sampling is faster when many draws are rejected.

### Fixed

- Exact enumeration accepts decoder inputs wider than `max_record_bits`
  when the sampling network has already identified a unique input.
- The ideal-state fingerprint in results no longer depends on where the target file is stored,
  so the same task run from two directories reports the same fingerprints.
  Ideal-state fingerprint values differ from those reported by earlier versions.
- The README, the user manual and the installation instructions link to magna's new home,
  [Qosmos-Technology/magna](https://github.com/Qosmos-Technology/magna). The old link to the user manual was broken.

## 0.2.0 (2026-10-26)

### Added

- A contribution guide, a release guide, this changelog, a pull request template, and tests on Linux and macOS
  with Python 3.11 and 3.14, including a test of the installed wheel, for every pull request.
- The installation guide shows how to install a released version from its tag.

### Changed

- Python 3.11 or newer is required. Python 3.10 reached its end of life in October 2026.

### Fixed

- The C++ extension builds on Linux with GCC 15. Some kernel headers used standard-library features
  whose headers only the macOS standard library included indirectly.

## 0.1.0 (2026-10-15)

First public release: the `magna` Python package and command, the user manual,
and the example tasks of the accompanying paper.
