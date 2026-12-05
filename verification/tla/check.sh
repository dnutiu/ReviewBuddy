#!/bin/sh
set -eu

jar=${1:?Usage: sh verification/tla/check.sh /path/to/tla2tools.jar}
case "$jar" in
    /*) ;;
    *) jar="$PWD/$jar" ;;
esac
test -r "$jar"

cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

check() {
    java -XX:+UseParallelGC -Xmx512m -jar "$jar" -workers 1 -difftrace \
        -metadir "$work/$2" -config "$2.cfg" "$1.tla"
}

expect_counterexample() {
    config=$1
    invariant=$2
    status=0
    check ReviewPublication "$config" > "$work/$config.log" 2>&1 || status=$?
    cat "$work/$config.log"
    if [ "$status" -ne 12 ] || ! grep -Fxq "Error: Invariant $invariant is violated." "$work/$config.log"; then
        printf 'Expected TLC exit 12 for invariant %s, got exit %s.\n' "$invariant" "$status" >&2
        return 1
    fi
}

check ReviewQueue ReviewQueue
check ReviewQueue QueueGlobalLimit
check ReviewQueue QueueProgress
check ReviewPublication ReviewPublication
expect_counterexample StaleSummary SummaryOnCurrentRevision
expect_counterexample DuplicateMarker UniqueMarkers
