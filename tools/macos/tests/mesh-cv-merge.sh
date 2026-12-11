#!/bin/sh
# Verify that mesh merging excludes every scan range containing a CV marker.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/victory-mesh-cv-merge.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT

cat > "$tmp/test.c" <<'C'
#include <assert.h>
typedef unsigned long long u64;
enum { K_PASS = 1, K_END_PASS = 2, K_MESH_CV = 44 };
C
awk '/^static int cv_merge_scan_has_cv\(/ { copy=1 } copy { print; if (/^}$/) exit }' \
    "$here/../metal-bridge.sh" >> "$tmp/test.c"
cat >> "$tmp/test.c" <<'C'
#define WORD(kind, length) ((u64)(kind) | ((u64)(length) << 16))
int main(void) {
    const u64 stream[] = {WORD(8,1), WORD(K_END_PASS,1), WORD(K_MESH_CV,8),
                          0,0,0,0,0,0,0, WORD(K_PASS,1)};
    assert(!cv_merge_scan_has_cv(stream, 11, 0, 0));
    assert(cv_merge_scan_has_cv(stream, 11, 2, 0));
    assert(cv_merge_scan_has_cv(stream, 11, 0, 11));
    assert(!cv_merge_scan_has_cv(stream, 11, 0, 2));
    assert(cv_merge_scan_has_cv(stream, 11, 0, 3));
    assert(cv_merge_scan_has_cv(stream, 11, 12, 0));
    const u64 invalid[] = {WORD(8,2)};
    assert(cv_merge_scan_has_cv(invalid, 1, 0, 0));
    const u64 hold[] = {WORD(K_MESH_CV,8),0,0,0,0,0,0,0};
    assert(cv_merge_scan_has_cv(hold, 8, 0, 0));
    return 0;
}
C
clang -std=c11 -Wall -Wextra -Werror "$tmp/test.c" -o "$tmp/test"
"$tmp/test"
