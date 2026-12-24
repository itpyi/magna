#!/bin/bash
# Use a trusted copy of this script on a disposable Mac without credentials.
set -euo pipefail
if [[ $# != 2 || $1 != --pr || ! $2 =~ ^[1-9][0-9]*$ ]]; then
    echo "Usage: ./scripts/check_macos.sh --pr NUMBER" >&2
    exit 2
fi
[[ $(uname -sm) == "Darwin arm64" ]] || { echo "Apple silicon required" >&2; exit 1; }
umask 077
helper="$(cd "$(dirname "$0")" && pwd)/macos_verification.py"
out=$(mktemp -d "/private/tmp/magna-macos-$2.XXXXXXXX")
echo "Logs and report: $out"
cd "$out"
python3 -I "$helper" prepare "$2" > revision.json
merge=$(python3 -I -c 'import json; print(json.load(open("revision.json"))["merge"])')

# Give the checkout and all build subprocesses a fresh home and no inherited tokens.
mkdir home tmp
clean=(env -i "HOME=$out/home" "TMPDIR=$out/tmp" "PATH=$PATH" LANG=en_US.UTF-8
       GIT_TERMINAL_PROMPT=0 GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null PIP_CONFIG_FILE=/dev/null)
"${clean[@]}" git init -q source
"${clean[@]}" git -C source fetch -q --depth=1 https://github.com/Qosmos-Technology/magna.git "refs/pull/$2/merge"
[[ $("${clean[@]}" git -C source rev-parse FETCH_HEAD) == "$merge" ]] || { echo "PR changed" >&2; exit 1; }
"${clean[@]}" git -C source checkout -q --detach FETCH_HEAD

# Each suite starts from the same clean tree and its own Python installation.
for version in 3.12 3.11 3.14; do
    echo "Testing Python $version"
    "${clean[@]}" git clone -q --no-local source "$version"
    (
        cd "$version"
        [[ $("${clean[@]}" git rev-parse HEAD) == "$merge" ]]
        "${clean[@]}" "python$version" -m venv .venv
        python="$PWD/.venv/bin/python"
        run=("${clean[@]}" "PATH=$PWD/.venv/bin:$PATH" "MAGNA_PYTHON=$python")
        "${run[@]}" "$python" -I -c 'import platform,sys
assert platform.machine() == "arm64" and platform.python_version().startswith(sys.argv[1] + ".")
print(platform.python_version())' "$version" > "$out/$version.python"
        run_check() {
            printf '+ %q ' "$1"
            printf '%q ' "${@:2}"
            printf '\n'
            "${run[@]}" "$@"
        }
        if [[ $version == 3.12 ]]; then
            run_check python -m pip install -r requirements.txt
            run_check python -m venv "$out/wheel"
            run_check "$out/wheel/bin/python" -m pip install --upgrade pip
            run_check "$out/wheel/bin/python" -m pip wheel --no-deps -w "$out/dist" .
            run_check "$out/wheel/bin/python" -m pip install "$out"/dist/*.whl ./tests/fixtures/basic/decoder_plugin
            run_check MAGNA_INSTALLED_PYTHON="$out/wheel/bin/python" ./scripts/python.sh \
                -m unittest discover -s tests/core -p test_installed_interface.py -v
        else
            run_check python -m pip install -r requirements.txt stim
            run_check ./scripts/python.sh scripts/build_native_core.py
            run_check ./scripts/python.sh scripts/project_checks.py --suite current
        fi
    ) > "$version.log" 2>&1
    tail -n 4 "$version.log"
done
python3 -I "$helper" report > report.tmp
mv report.tmp report.md
cat report.md
