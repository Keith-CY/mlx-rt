#!/bin/bash
# One round of the single-client comparison of two builds: bench.py's workload 1 in a server of
# its own for each build, then SiliconBench's chat split at concurrency 1 (a fresh server each),
# the builds alternating in the order given. The load averages, Low Power Mode and the busiest
# processes go into holds.txt before and after every run, and every 5 s into load-<round>.txt.
#
#   run.sh <round> <commit> <commit>
#
# Environment: ROOT (a checkout of this repository, for tools/bench), PY (a Python with
# `tokenizers` and `aiohttp`), MODEL (the model directory), BIN (the directory of the builds, named
# serve-<commit>), SB (SiliconBench's scripts directory at 58cc538), PROMPTS (the directory of its
# prompt files at 3e9fa20), OUT (where the results go).
set -eu
round=$1
shift
builds=("$@")
mkdir -p "$OUT"

state() {
	echo "$(date '+%F %T') $1: lowpowermode $(pmset -g | awk '/lowpowermode/ {print $2}'), load averages $(sysctl -n vm.loadavg | tr -d '{}' | xargs)" >>"$OUT/holds.txt"
	ps -Ao pcpu=,comm= -r | head -5 | sed 's/^/    /' >>"$OUT/holds.txt" || true
}

(while true; do
	echo "$(date '+%T') $(sysctl -n vm.loadavg | tr -d '{}' | xargs) | $(ps -Ao pcpu=,comm= -r | head -3 | awk '{printf "%s %s; ", $1, $NF}')" || true
	sleep 5
done) >>"$OUT/load-r$round.txt" 2>&1 &
sampler=$!
trap 'kill $sampler 2>/dev/null || true' EXIT

state "round $round start"
for build in "${builds[@]}"; do
	state "r$round $build workload 1 start"
	"$PY" "$ROOT/tools/bench/bench.py" run --server serve --model "$MODEL" --workloads 1 --runs 5 \
		--out "$OUT/r$round-$build-w1" --command "$BIN/serve-$build --model {model} --port {port}"
	state "r$round $build workload 1 end"
done
for build in "${builds[@]}"; do
	state "r$round $build chat c1 start"
	"$PY" "$ROOT/tools/bench/siliconbench.py" level --benchmark "$SB/benchmark.py" --python "$PY" \
		--name "r$round-$build" --command "$BIN/serve-$build --model {model} --port {port}" \
		--model "$MODEL" --split chat --concurrency 1 --prompts "$PROMPTS/chat_benchmark_prompts.json" \
		--stats --out "$OUT/sb"
	state "r$round $build chat c1 end"
done
state "round $round end"
