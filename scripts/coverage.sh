#!/bin/sh
# Line/region coverage for the Rust core using LLVM source-based coverage (no extra crates).
# Requires: rustup component add llvm-tools-preview
set -e
[ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
cd "$(dirname "$0")/.."
SYSROOT=$(rustc --print sysroot)
BIN=$(ls -d "$SYSROOT"/lib/rustlib/*/bin | head -1)
OUT=target/coverage
rm -rf "$OUT" && mkdir -p "$OUT"
RUSTFLAGS="-C instrument-coverage" LLVM_PROFILE_FILE="$PWD/$OUT/tn-%p-%m.profraw" \
  cargo test -p tn-core --target-dir target/cov -q 2>&1 | grep -E "test result|FAILED|panicked" || true
"$BIN/llvm-profdata" merge -sparse "$OUT"/*.profraw -o "$OUT/tn.profdata"
TESTBIN=$(find target/cov/debug -name 'tn_core-*' -type f -perm -111 | head -1)
"$BIN/llvm-cov" report "$TESTBIN" -instr-profile="$OUT/tn.profdata" \
  --ignore-filename-regex='(\.cargo|rustc|/tests/|testutil)' "$@"
