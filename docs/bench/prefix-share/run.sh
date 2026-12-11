#!/bin/bash
# Runs of the prefix cache's share: one workload against one build, a fresh server for each
# setting, in the order given. The load averages, Low Power Mode and the busiest processes go into
# holds.txt before and after every run, and every 5 s into load-<tag>.txt.
#
#   run.sh <tag> <workload> <setting>...
#
# Workloads: conv16 (16 conversations with histories of 1024 tokens of their own, 16 clients, 3
# turns), conv16L (16 of 3072 tokens, 2 turns), conv32 (32 of 768 tokens, 16 clients, 2 turns),
# agent (16 sessions after one system text of 4096 tokens, 8 clients, 4 tool outputs of 1024
# tokens each), sb-c8 and sb-c16 (SiliconBench's agent split at concurrency 8 and 16).
# Settings: P2, P4 (`--prefix-cache 2`, `4`), P7 (the default, a 32nd of the budget: 7.0 GiB on
# the Apple M3 Ultra 256 GB), Poff (`--prefix-cache off`: nothing but the pool and the budget
# bounds it), P2D (`--prefix-cache 2` with the disk tier on, its files limited to 6 GiB, in a new
# directory removed after the run).
#
# Environment: ROOT (a checkout of this repository, for tools/bench), PY (a Python with
# `tokenizers` and `aiohttp`), MODEL, SERVE (the build), SB (SiliconBench's scripts directory at
# 58cc538), PROMPTS (its prompt files at 3e9fa20), OUT (where the results go), DISK (a directory
# for the disk tier's files).
set -eu
tag=$1
workload=$2
shift 2
mkdir -p "$OUT"

state() {
	echo "$(date '+%F %T') $1: lowpowermode $(pmset -g | awk '/lowpowermode/ {print $2}'), load averages $(sysctl -n vm.loadavg | tr -d '{}' | xargs)" >>"$OUT/holds.txt"
	ps -Ao pcpu=,comm= -r | head -5 | sed 's/^/    /' >>"$OUT/holds.txt" || true
}

(while true; do
	echo "$(date '+%T') $(sysctl -n vm.loadavg | tr -d '{}' | xargs) | $(ps -Ao pcpu=,comm= -r | head -3 | awk '{printf "%s %s; ", $1, $NF}')" || true
	sleep 5
done) >>"$OUT/load-$tag.txt" 2>&1 &
sampler=$!
trap 'kill $sampler 2>/dev/null || true' EXIT

for setting in "$@"; do
	disk=""
	case $setting in
	P2) flags="--prefix-cache 2" ;;
	P4) flags="--prefix-cache 4" ;;
	P7) flags="" ;;
	Poff) flags="--prefix-cache off" ;;
	P2D)
		disk="$DISK/$tag-$workload"
		rm -rf "$disk"
		flags="--prefix-cache 2 --disk-cache $disk --disk-cache-limit 6"
		;;
	*) echo "no setting $setting" >&2 && exit 2 ;;
	esac
	command="$SERVE --model {model} --port {port} $flags"
	name="$tag-$workload-$setting"
	state "$name start"
	case $workload in
	conv16)
		"$PY" "$ROOT/tools/bench/prefix_share.py" conversations --model "$MODEL" --out "$OUT/$name.json" \
			--command "$command" --conversations 16 --clients 16 --history 1024 --turns 3
		;;
	conv16L)
		"$PY" "$ROOT/tools/bench/prefix_share.py" conversations --model "$MODEL" --out "$OUT/$name.json" \
			--command "$command" --conversations 16 --clients 16 --history 3072 --turns 2
		;;
	conv32)
		"$PY" "$ROOT/tools/bench/prefix_share.py" conversations --model "$MODEL" --out "$OUT/$name.json" \
			--command "$command" --conversations 32 --clients 16 --history 768 --turns 2
		;;
	agent)
		"$PY" "$ROOT/tools/bench/prefix_share.py" agent --model "$MODEL" --out "$OUT/$name.json" \
			--command "$command" --sessions 16 --clients 8 --system 4096 --steps 4 --tool 1024
		;;
	sb-c8 | sb-c16)
		"$PY" "$ROOT/tools/bench/siliconbench.py" level --benchmark "$SB/benchmark.py" --python "$PY" \
			--name "$tag-$setting" --command "$command" --model "$MODEL" --split agent \
			--concurrency "${workload#sb-c}" --prompts "$PROMPTS/agent_benchmark_prompts.json" --stats --out "$OUT/sb"
		;;
	*) echo "no workload $workload" >&2 && exit 2 ;;
	esac
	if [ -n "$disk" ]; then
		du -sk "$disk" | awk '{print "    disk tier at the end: " $1 " KiB"}' >>"$OUT/holds.txt"
		rm -rf "$disk"
	fi
	state "$name end"
done
