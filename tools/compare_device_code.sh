#!/usr/bin/env bash
# compare_device_code.sh - check that a change left the device code (kernels) unchanged
#
# Usage: tools/compare_device_code.sh <git-rev> [<name> ...]
#
# Compiles the device code of src/<name>.cpp once from <git-rev> and once from the
# working tree to GPU assembly and compares the two. For host-only changes (for
# example the shared header src/common/bench.h) the assembly must be identical.
# Default: all benchmarks in src/. Compiler $HIPCC (default: hipcc), architecture
# from config/system.cfg (like build.sh).

set -uo pipefail

SUITE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
# shellcheck source=../lib/common.sh
source "$SUITE_DIR/lib/common.sh"

REV=${1:?usage: compare_device_code.sh <git-rev> [<name> ...]}
shift
HIPCC=${HIPCC:-hipcc}
FLAGS=(-O3 -std=c++17 -ffp-contract=fast)

comp_load "$SUITE_DIR/config/system.cfg"
report_errors "aborted" || exit 1
ARCH=${COMP[arch]}

NAMES=("$@")
if ((${#NAMES[@]} == 0)); then
    for f in "$SUITE_DIR"/src/*.cpp; do NAMES+=("$(basename -- "$f" .cpp)"); done
fi

TMP=$(mktemp -d) || die "cannot create a temporary directory"
trap 'rm -rf -- "$TMP"' EXIT
mkdir -p "$TMP/old" "$TMP/new"

# old tree: src/ of <git-rev>; new tree: src/ of the working tree
git -C "$SUITE_DIR" archive "$REV" src | tar -x -C "$TMP/old" || die "cannot read src/ of '$REV'"
cp -R -- "$SUITE_DIR/src" "$TMP/new/"

# device_asm <tree> <name>: GPU assembly of one benchmark, without lines that
# contain the file path (they differ between the two trees by construction)
device_asm() {
    (cd "$TMP/$1/src" &&
     "$HIPCC" "${FLAGS[@]}" "--offload-arch=$ARCH" --offload-device-only -S "$2.cpp" -o - 2>/dev/null) |
        grep -v -e '\.file' -e "$TMP"
}

same=0; differ=()
for name in "${NAMES[@]}"; do
    if [[ ! -r $TMP/old/src/$name.cpp ]]; then
        info "$name: not in $REV, skipped"
        continue
    fi
    device_asm old "$name" >"$TMP/$name.old.s"
    device_asm new "$name" >"$TMP/$name.new.s"
    if [[ ! -s $TMP/$name.old.s || ! -s $TMP/$name.new.s ]]; then
        err "$name: compilation failed"
        differ+=("$name")
    elif cmp -s "$TMP/$name.old.s" "$TMP/$name.new.s"; then
        info "$name: device code identical"
        same=$((same + 1))
    else
        err "$name: device code differs (diff of the first lines below)"
        diff "$TMP/$name.old.s" "$TMP/$name.new.s" | head -20 >&2
        differ+=("$name")
    fi
done

info "identical: $same, different or failed: ${#differ[@]}"
((${#differ[@]} == 0))
