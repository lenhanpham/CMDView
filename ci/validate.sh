#!/usr/bin/env bash
# CMDView Layer 1 Common Rust Static Validation
#
# Runs formatting checks, compilation checks, and Clippy lints across BOTH the
# default GPU+CPU configuration and the pure-CPU (`--no-default-features`)
# configuration so CPU/GPU build parity is verified on every push and PR.
#
# Environment overrides:
#   CARGO_EXTRA_ARGS="--offline"   Extra flags forwarded to cargo check/clippy (parsed via shlex.split)
#   FMT_SCOPE="diff|file|all"      rustfmt scope (default: diff)
#   FMT_ENFORCE="0|1"              Hard-fail on diff rustfmt drift (default: 0; 1 when FMT_SCOPE=all)
#   CLIPPY_SCOPE="diff|all"        Clippy style warning scope (default: diff)
#   CLIPPY_STYLE_ENFORCE="0|1"     Hard-fail on diff style warnings (default: 0; correctness & mod_module_files always hard-fail)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if python3 -c "import tomllib" >/dev/null 2>&1; then
    PYTHON_BIN="python3"
else
    PYTHON_BIN="python"
fi

EXTRA_ARGS=()
if [[ -n "${CARGO_EXTRA_ARGS:-}" ]]; then
    while IFS= read -r -d '' arg; do
        EXTRA_ARGS+=("$arg")
    done < <(
        "$PYTHON_BIN" -c 'import os, shlex, sys; sys.stdout.buffer.write(b"".join(a.encode("utf-8") + b"\0" for a in shlex.split(os.environ["CARGO_EXTRA_ARGS"])))'
    )
fi

echo "[validate] 1/4 Checking Rust formatting (scope=${FMT_SCOPE:-diff})..."
"$PYTHON_BIN" "$REPO_ROOT/ci/run-tests.py" --repo-root "$REPO_ROOT" --check-fmt

echo "[validate] 2/4 Running cargo check (default GPU + CPU fallback)..."
cargo check --all-targets ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

echo "[validate] 3/4 Running cargo check (pure-CPU --no-default-features)..."
cargo check --no-default-features --all-targets ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

echo "[validate] 4/4 Running cargo clippy across GPU and pure-CPU targets (scope=${CLIPPY_SCOPE:-diff})..."
"$PYTHON_BIN" "$REPO_ROOT/ci/run-tests.py" --repo-root "$REPO_ROOT" --check-clippy

echo "[validate] All static validation checks passed."
