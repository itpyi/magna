# Contributing to magna

Bug reports, documentation fixes, new examples and kernel improvements are welcome.
This page explains how to build and test magna, what a pull request should contain,
and what happens before it is merged.

## Issues

Report a bug with the circuit file, task, command and output that show it, cut down as far as you can,
together with the magna version (`pip show magna-quantum`, or the commit you built),
your Python version and your operating system.
Questions and feature ideas are welcome as issues too.

## Agree on a plan before a larger change

Open an issue and agree on a plan with a maintainer before you write a pull request that

- changes the C++ kernel or sampling,
- changes the public interface (Python API, command line, result fields) or a circuit or task file format, or
- adds a feature.

The issue describes the problem the change solves, what it will and will not cover, and how we will tell that it works.
For an optimization, name the cases you will measure, the simplest existing way to get the same result,
and the improvement over it that would make the change worthwhile.
The plan is agreed once a maintainer accepts it on the issue; then link the issue from your pull request.
A pull request in these areas without an agreed plan is converted to a draft until one exists, and nothing in it is lost.

Other changes can go straight to a pull request: documentation, tests, examples, CI and tooling,
and bug fixes that come with a test that fails without the fix.
If you are not sure which kind your change is, open the issue first.

## Build and test

You need Python 3.11 or later with development headers, and a C++17 compiler.
Work in a virtual environment in `.venv`, which `scripts/python.sh` uses automatically:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
./scripts/python.sh scripts/build_native_core.py
./scripts/python.sh scripts/project_checks.py --suite current
./scripts/python.sh scripts/project_docs.py check
```

Rebuild after every change under `core/magna/native/`.
The build and the tests compile with `clang++`. Without it, build with `--cxx g++`
and run the tests with the environment variable `CXX=g++`.
The test suite also compiles the native headers on their own and runs some of them under
the undefined-behaviour sanitizer. Install [Stim](https://github.com/quantumlib/Stim)
(`.venv/bin/python -m pip install stim`) to include the tests that compare gates and records with it.

The installed-wheel tests are skipped unless you point them at an installation.
This recipe starts from fresh folders, so a second run tests the new build rather than the old one:

```sh
rm -rf /tmp/magna-wheel /tmp/magna-dist
python3 -m venv /tmp/magna-wheel
/tmp/magna-wheel/bin/python -m pip wheel --no-deps -w /tmp/magna-dist .
/tmp/magna-wheel/bin/python -m pip install /tmp/magna-dist/*.whl ./tests/fixtures/basic/decoder_plugin
MAGNA_INSTALLED_PYTHON=/tmp/magna-wheel/bin/python ./scripts/python.sh -m unittest discover -s tests/core -p test_installed_interface.py
```

[How it works](docs/software/architecture/index.md) describes the pipeline
and what each directory under `core/magna/native/` is responsible for.

## Design rules

magna is a general simulator: protocols enter as circuit files and decoders as registered functions.
Changes to the package keep to these rules.

- Algorithms belong in the C++ kernel. Python adapts inputs and results and connects your decoder functions.
- The kernel contains no protocol-specific code: no circuit generators, stored answers or experiment-tuned settings.
- Decoders and other classical controllers see only reported measurement data, their static configuration
  and their own earlier decisions. A correction that fails is evaluated as the physical output it produces;
  it never stops the simulation or adds postselection.
- Existing decoder functions keep working without changes.
- The public interface (Python API, command line, result fields, circuit and task files) stays stable.
  A change to it updates the user manual in `docs/software/` in the same pull request.

## Pull requests

Keep one pull request to one change: a feature, an optimization and a refactor are three pull requests.
The pull request template asks for the following.

- **Purpose.** What changes and why, with a link to the agreed issue when the change needs one.
- **Scope.** The parts of the repository the change is meant to touch, and a reason for each changed file outside them.
  Reviewers check every changed file against this.
- **Interface, format and results.** Whether the public interface, the file formats or any numerical result changes.
  An optimization or refactor should leave the results of a seeded run unchanged; say so if they change.
- **Tests.** New behaviour comes with tests; a bug fix comes with a test that fails without the fix.
- **Changelog.** A change that users would notice adds a line under "Unreleased" in [CHANGELOG.md](CHANGELOG.md).
- **Measurements.** A performance or accuracy number names the commit it was measured on
  (normally the pull request's final commit), the machine and the command that reproduces it.
- **AI tools (optional).** You may say which AI tools helped. Either way you are responsible for every line
  and should be able to answer review questions about it.
  If a coding agent works on magna for you, point it to [AGENTS.md](AGENTS.md).

## Review

1. **CI.** Every push builds and tests on Linux and macOS with Python 3.11 and 3.14,
   and tests an installed wheel. A first-time contributor's CI starts after a maintainer approves it.
   If GitHub cannot assign a hosted Mac, a maintainer can [verify macOS locally](#local-macos-verification).
2. **Review summary.** CI also compares the description with the changed files and lists anything left open,
   such as a file outside the declared scope. It never blocks a pull request, and editing the description reruns it.
   To read it, open **Details** next to the *Review summary* check, then **Summary**.
3. **Seeded results.** For a change to the package, CI runs fixed tasks with the same seeds on `main` and on the
   pull request and lists every field that differs. It never blocks a pull request, and it warns only if
   the description says seeded results are unchanged. Read it the same way, under the *Seeded results* check.
4. **Scope and code.** A maintainer checks that the change follows the agreed plan, if it needed one,
   and that each changed file serves the stated purpose, then reviews the code.
5. **Benchmarks.** For a change to the C++ kernel or to sampling, the maintainers run a fixed benchmark suite,
   kept outside this repository, on a fixed machine, comparing `main` with the pull request.
   Every case that becomes 5% or more slower, or needs 5% or more additional peak memory,
   is reported in the pull request, and the maintainers decide whether the change is worth it.
   The suite does not run the CUDA sampler, so a change to it reports GPU measurements in the pull request.
   Benchmarks you run yourself are welcome as additional information.
6. **Merge.** Pull requests are squash-merged, so each becomes one commit on `main`.
   [RELEASING.md](RELEASING.md) explains how merged changes become a release.

## Local macOS verification

Hosted tests are the default. For a pull request, **Check macOS runner availability**
can request local verification only after Linux passes and GitHub explicitly reports
that the macOS job never acquired a runner and ran no steps.
Manual cancellations, superseded runs, build failures and test timeouts do not qualify.
If the check cannot confirm a shortage, rerun the macOS job or fix the failure.

A member of the `magna-release` team can complete the verification.

1. Open the check summary and note the PR head, tested merge and hosted job.
   Review the changes before running them. Use a disposable Apple silicon Mac or macOS VM
   with no personal files, credentials or access to private services.
   The helper clears inherited environment variables and uses fresh directories,
   but a virtual environment alone cannot isolate untrusted code.
2. From a trusted checkout of `main` on that machine, run the following command with the PR number.
   Git, Apple clang and arm64 `python3.11`, `python3.12` and `python3.14` must be on `PATH`.

   ```sh
   ./scripts/check_macos.sh --pr 36
   ```

   The helper fetches the PR merge commit and builds a fresh Python 3.12 wheel.
   It tests the installation with the example decoder plugin, then rebuilds from source
   and runs the current suite with Stim on Python 3.11 and 3.14.
   Each suite has its own checkout, virtual environment and log in the printed directory.
3. Check the logs, skips, machine details and commit IDs against the check summary.
   A failed or incomplete run cannot produce a passing report.
   Post the contents of `report.md` as a new PR comment from your own GitHub account.
   Review the report for sensitive information before posting. Keep raw logs local.
4. In the same Actions run, select **Review deployments**, approve **macos-verification**
   and check the **Tests passed** summary for the link to your report.
   A new commit, changed merge or new macOS attempt requires fresh verification.
   The hosted job remains cancelled. Linux tests and the documentation build remain required.

The repository environment `macos-verification` requires a reviewer from
`Qosmos-Technology/magna-release`, disallows administrator bypass and needs no secrets.
The approval job never checks out the PR. The final check matches the report author to
the environment approval and verifies all three suites for this revision and attempt.

## License

magna is distributed under the Mozilla Public License 2.0 (see [LICENSE](LICENSE)).
Contributions are accepted under the same license.
