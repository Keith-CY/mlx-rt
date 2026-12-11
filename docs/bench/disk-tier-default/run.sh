#!/bin/bash
# Runs of the prefix cache's disk tier at its defaults: one workload, a fresh server for each
# setting, in the order given. Before every run, it waits until no program but these runs takes
# more than half a core. The load averages, Low Power Mode, the free space on the volume, swap
# (`vm.swapusage`, and the pages swapped in and out since the system started), the memory
# pressure level and the busiest processes go into holds.txt before and after every run, and
# every 5 s (without the pages) into load-<tag>.txt.
#
#   run.sh <tag> <workload> <setting>...
#
# The rounds were (round 1 with this script before T16X was added)
#
#   for w in conv8 conv8L conv16 agent common; do run.sh r1 $w T0 T16; done
#   KEEP=1 run.sh r1 sb-c2 T0 T16; run.sh r1 startup T0 T16F; run.sh r1 sb-c2 T16F; rm -r $DISK/full
#   run.sh r1 startup T16
#   for w in conv8 conv8L conv16 agent; do run.sh r2 $w T16X T16 T0; done
#   run.sh r2 common T16 T0; run.sh r2 sb-c2 T16X T16 T0
#   for w in conv8 conv8L conv16 agent sb-c2; do run.sh r3 $w T16 T16X; done
#
# Workloads, those of prefix-share/run.sh scaled to an Apple M2 16 GB (8 clients at most, shorter
# texts: see docs/bench.md): conv8 (8 conversations with histories of 1024 tokens of their own, 8
# clients, 3 turns), conv8L (8 of 2048 tokens, 2 turns), conv16 (16 of 768 tokens, 8 clients, 2
# turns: more conversations than clients), agent (8 sessions after one system text of 2048
# tokens, 4 clients, 3 tool outputs of 512 tokens each), sb-c2 (SiliconBench's agent split, its
# first 20 requests, at concurrency 2), common (bench.py's workloads 1, 3, 6 and 9, three runs
# each, in one server), startup (the server started and stopped three times: the time to answer
# /v1/models and to give a first token, and from SIGTERM to the process's end).
# Settings: T0 (the defaults: the prefix cache a 32nd of the memory budget, 0.37 GiB on the Apple
# M2 16 GB, and no disk tier), T16 (the same with `--disk-cache <dir>` at its default limit of
# 16 GiB, in a new directory removed after the run, or kept as $DISK/full when KEEP=1), T16F
# (the directory kept as $DISK/full, left in place: a server started again on a full tier), and
# T16X (T16 with the build $SERVEX: the change that reads back blocks and snapshots still on their
# way to the files).
#
# Environment: ROOT (a checkout of this repository, for tools/bench), PY (a Python with `tokenizers`
# and `aiohttp`), MODEL, SERVE (the build), SB (SiliconBench's scripts directory at 58cc538),
# PROMPTS (its prompt files at 3e9fa20), SERVEX (the build of T16X), OUT (where the results go),
# DISK (a directory for the disk tier's directories), FLOOR (the free space in GiB below which
# nothing starts, 20 by default; a run with the tier starts only with room for a full tier, 17 GiB,
# above it), PYF (what runs SiliconBench's benchmark.py, which needs Python 3.10 or later: with
# Python 3.9, a script that runs `$PY future.py "$@"`; PY when not set).
set -eu
tag=$1
workload=$2
shift 2
mkdir -p "$OUT" "$DISK"

free_gib() {
	df -k "$DISK" | awk 'NR == 2 {printf "%.1f", $4 / 1048576}'
}

# the busiest processes, "<%CPU> <name>; " each, from `ps -Ao pid=,pcpu=,comm= -r` on standard input:
# the executable's name when it is one of these, else "(another program)"
KNOWN=" mlx-rt-serve python python3 Python bash sh zsh ps awk sed sleep find du stat tar rm curl kernel_task launchd WindowServer loginwindow Finder Dock Terminal mds mds_stores mdworker mdworker_shared corespotlightd Spotlight logd dasd notifyd sysmond powerd coreaudiod cfprefsd distnoted trustd opendirectoryd syspolicyd backupd softwareupdated photoanalysisd mediaanalysisd node osascript "
named() {
	awk -v known="$KNOWN" -v limit="${1:-3}" -v skip="${2:-}" '
		BEGIN {n = split(skip, s, " "); for (i = 1; i <= n; i++) own[s[i]] = 1}
		($1 in own) {next}
		{name = $3; m = split(name, p, "/"); name = p[m]; if (index(known, " " name " ") == 0) name = "(another program)"
		 printf "%s %s; ", $2, name; if (++count == limit) exit}'
}

memory() {
	echo "swap $(sysctl -n vm.swapusage | awk '{print $6}') used, pressure level $(sysctl -n kern.memorystatus_vm_pressure_level)"
}

state() {
	echo "$(date '+%F %T') $1: lowpowermode $(pmset -g | awk '/lowpowermode/ {print $2}'), load averages $(sysctl -n vm.loadavg | tr -d '{}' | xargs), free $(free_gib) GiB, $(memory), $(vm_stat | awk '/Swapins|Swapouts/ {gsub(/\./, "", $2); printf "%s %s ", $1, $2}')" >>"$OUT/holds.txt"
	# the executables' names only
	echo "    $(ps -Ao pid=,pcpu=,comm= -r | named 5)" >>"$OUT/holds.txt" || true
}

(while true; do
	echo "$(date '+%T') $(sysctl -n vm.loadavg | tr -d '{}' | xargs) free $(free_gib) $(memory) | $(ps -Ao pid=,pcpu=,comm= -r | named 3)" || true
	sleep 5
done) >>"$OUT/load-$tag.txt" 2>&1 &
sampler=$!
trap 'kill $sampler 2>/dev/null || true' EXIT

# what a directory of the tier holds: its bytes on the volume, its files by kind
tier_files() {
	local dir=$1 name=$2
	{
		echo "$name"
		du -sk "$dir" | awk '{print "  on the volume: " $1 " KiB"}'
		echo "  block files: $(find "$dir" -name '*.block.safetensors' | wc -l | xargs)"
		echo "  snapshot files: $(find "$dir" -name '*.snapshot.safetensors' | wc -l | xargs)"
		echo "  partial files: $(find "$dir" -name '*.partial' | wc -l | xargs)"
		find "$dir" -name '*.safetensors' -exec stat -f %z {} + | awk '{s += $1} END {print "  bytes of the files: " s + 0}'
	} >>"$OUT/tier-files.txt"
}

# the processes of these runs: this script's and its descendants'
ours() {
	ps -Ao pid=,ppid= | awk -v root=$$ '{parent[$1] = $2} END {for (p in parent) {q = p; while (q != "" && q != root && q != 1 && q != 0) q = parent[q]; if (q == root) print p}; print root}'
}

# waits until no other program takes more than half a core (ps's %CPU, a decaying average)
quiet() {
	local waited=0
	while true; do
		busy=$(ps -Ao pid=,pcpu=,comm= -r | awk '$2 > 50' | named 10 "$(ours | tr '\n' ' ')")
		[ -z "$busy" ] && break
		[ $waited = 0 ] && echo "$(date '+%F %T') waiting for: $busy" >>"$OUT/holds.txt"
		waited=$((waited + 30))
		sleep 30
	done
	[ $waited = 0 ] || echo "$(date '+%F %T') waited $waited s" >>"$OUT/holds.txt"
}

floor=${FLOOR:-20}
for setting in "$@"; do
	need=$floor
	[ "${setting#T16}" != "$setting" ] && [ "$setting" != T16F ] && need=$((floor + 17))
	if [ "$(free_gib | cut -d. -f1)" -lt $need ]; then
		echo "less than $need GiB free: not starting $tag-$workload-$setting" | tee -a "$OUT/holds.txt" >&2
		exit 3
	fi
	quiet
	disk=""
	case $setting in
	T0) flags="" ;;
	T16 | T16X)
		disk="$DISK/$tag-$workload"
		rm -rf "$disk"
		flags="--disk-cache $disk"
		;;
	T16F)
		[ -d "$DISK/full" ] || { echo "T16F needs $DISK/full" >&2 && exit 2; }
		flags="--disk-cache $DISK/full"
		;;
	*) echo "no setting $setting" >&2 && exit 2 ;;
	esac
	serve=$SERVE
	[ "$setting" = T16X ] && serve=$SERVEX
	command="$serve --model {model} --port {port} $flags"
	name="$tag-$workload-$setting"
	state "$name start"
	case $workload in
	conv8)
		"$PY" "$ROOT/tools/bench/prefix_share.py" conversations --model "$MODEL" --out "$OUT/$name.json" \
			--command "$command" --conversations 8 --clients 8 --history 1024 --turns 3
		;;
	conv8L)
		"$PY" "$ROOT/tools/bench/prefix_share.py" conversations --model "$MODEL" --out "$OUT/$name.json" \
			--command "$command" --conversations 8 --clients 8 --history 2048 --turns 2
		;;
	conv16)
		"$PY" "$ROOT/tools/bench/prefix_share.py" conversations --model "$MODEL" --out "$OUT/$name.json" \
			--command "$command" --conversations 16 --clients 8 --history 768 --turns 2
		;;
	agent)
		"$PY" "$ROOT/tools/bench/prefix_share.py" agent --model "$MODEL" --out "$OUT/$name.json" \
			--command "$command" --sessions 8 --clients 4 --system 2048 --steps 3 --tool 512
		;;
	sb-c2)
		"$PY" "$ROOT/tools/bench/siliconbench.py" level --benchmark "$SB/benchmark.py" --python "${PYF:-$PY}" \
			--name "$tag-$setting" --command "$command" --model "$MODEL" --split agent --concurrency 2 \
			--requests 20 --prompts "$PROMPTS/agent_benchmark_prompts.json" --stats --out "$OUT/sb"
		;;
	common)
		"$PY" "$ROOT/tools/bench/bench.py" run --server serve --model "$MODEL" --workloads 1,3,6,9 --runs 3 \
			--out "$OUT/$name" --command "$command"
		;;
	startup)
		"$PY" - "$ROOT" "$MODEL" "$command" "$OUT/$name.json" <<'PY'
import importlib.util, json, pathlib, sys, time
root, model, command, out = sys.argv[1:]
spec = importlib.util.spec_from_file_location("bench", pathlib.Path(root) / "tools/bench/bench.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
runs = []
for n in range(3):
    server = bench.Server(command, out[: -len(".json")] + f"-{n}.log")
    startup = server.start(model)
    asked = time.perf_counter()
    server.stop()
    runs.append({**startup, "stopping_s": time.perf_counter() - asked})
pathlib.Path(out).write_text(json.dumps({"command": command, "machine": bench.machine(), "runs": runs}, indent=1))
print(out, runs)
PY
		;;
	*) echo "no workload $workload" >&2 && exit 2 ;;
	esac
	[ "$setting" = T16F ] && tier_files "$DISK/full" "$name"
	if [ -n "$disk" ]; then
		tier_files "$disk" "$name"
		if [ "${KEEP:-0}" = 1 ]; then
			rm -rf "$DISK/full"
			mv "$disk" "$DISK/full"
		else
			rm -rf "$disk"
		fi
	fi
	state "$name end"
done
