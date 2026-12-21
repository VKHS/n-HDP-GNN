#!/usr/bin/env bash
# The network smoke test: does every networking part of the repository work, end to end, on an emulated copy of the
# testbed's star (scripts/emulate_star.py)? A few minutes on one Linux machine; needs root. Every step's records are
# checked by scripts/net_smoke_check.py against what a working stack must give; the criteria catch what does not work,
# not differences in speed between machines (docs/NETWORK.md, "Smoke test").
#
#   sudo ./scripts/net_smoke.sh                   # 4 emulated nodes
#   sudo NODES=6 ./scripts/net_smoke.sh
#   tail -f logs/net_smoke/net_smoke.out          # follow it from another terminal
#
# Steps (logs in LOGS/<step>.out and .err, records in OUT):
#   star          build the star: one namespace per node, the plan's addresses, 1 Gbit/s shapers, offloads off
#   ping          every pair answers, round trip below 1 ms                                  (scripts/net_matrix.py)
#   links         every link alone carries 80% to 101% of 1 Gbit/s Ethernet's goodput
#   incast        NODES-1 senders into one port, counted by the receiver: never above the line, the port stays busy
#   netbench-p2   the collectives between two nodes: bytes per call, start-up and rate         (nhdp_gnn.netbench)
#   netbench-pN   all-reduce, broadcast and all-to-all at NODES ranks: gloo's algorithms from the bytes per call
#   replay        every arm of the communication study on Cora at NODES ranks: wire bytes against the code's count
#   train-halo    distributed GCN training on Cora with a halo across the emulated nodes      (nhdp_gnn.distributed)
#   train-nhdp    distributed n-HDP-GNN training on Cora, cut edges dropped
#   slow-link     one node's link at 100 Mbit/s: the ring all-reduce slows down
#   killed-rank   one rank killed during an all-reduce: the others stop with an error          (scripts/net_fault.py)
#   link-down     one node's cable pulled during an all-reduce: the others stop after gloo's time limit
#   delay         a fixed delay per hop (needs the kernel's netem qdisc; skipped without it)
#   teardown      nothing of the star is left
# At the end: OUT/report.md and report.json, OUTPUTS/minimal.zip (records and report) and OUTPUTS/full.zip (with the
# logs); the exit status is 1 if any check failed.
#
# Environment (default in brackets):
#   PYTHON   the Python with torch and torch_geometric [python3];  REPO [the directory above this script]
#   NODES    emulated nodes and ranks [4];  ONLY  run only the steps whose name contains this text [""]
#   OUT, LOGS, OUTPUTS  [runs/net/smoke, logs/net_smoke, outputs/net_smoke]
set -uo pipefail

REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}
cd "$REPO" || exit 2
PYTHON=${PYTHON:-python3}
NODES=${NODES:-4}
ONLY=${ONLY:-""}
OUT=${OUT:-runs/net/smoke}
LOGS=${LOGS:-logs/net_smoke}
OUTPUTS=${OUTPUTS:-outputs/net_smoke}
DELAY_US=${DELAY_US:-250}
STAR=(python3 scripts/emulate_star.py --state "$OUT/star.json")
CHECK=(python3 scripts/net_smoke_check.py --out "$OUT" --nodes "$NODES" --delay-us "$DELAY_US")
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$PATH:/usr/sbin:/sbin"          # ip, tc, ethtool

[[ $(id -u) == 0 ]] || { echo "needs root (network namespaces, veth pairs, a bridge, qdiscs)" >&2; exit 2; }
(( NODES >= 3 )) || { echo "NODES must be 3 or more" >&2; exit 2; }
for tool in ip tc ethtool iperf3 ss ping; do
  command -v "$tool" > /dev/null || { echo "$tool not found (Ubuntu: apt install iproute2 ethtool iperf3 iputils-ping)" >&2; exit 2; }
done
rm -rf "$OUT" && mkdir -p "$OUT" "$LOGS" "$OUTPUTS"
: > "$LOGS/net_smoke.out"; : > "$LOGS/net_smoke.err"
exec > >(tee -a "$LOGS/net_smoke.out") 2> >(tee -a "$LOGS/net_smoke.err" >&2)
say() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"; }
trap '"${STAR[@]}" down > /dev/null 2>&1' EXIT
want() { [[ -z "$ONLY" || "$1" == *"$ONLY"* ]]; }

# run NAME COMMAND...: run COMMAND with its output in LOGS/NAME.out and .err, then the checks of NAME
run() {
  local name=$1; shift
  want "$name" || return 0
  say "start $name"
  local t0=$SECONDS status=0
  "$@" > "$LOGS/$name.out" 2> "$LOGS/$name.err" || status=$?
  (( status == 0 )) || say "$name exited with $status; see $LOGS/$name.err"
  "${CHECK[@]}" "$name" 2>> "$LOGS/net_smoke.err" | sed 's/^/    /'
  say "done $name in $((SECONDS - t0))s"
}
ranks() {  # ranks NAME COMMAND...: one process per node under emulate_star.py run
  local name=$1; shift
  "${STAR[@]}" run --world "$NODES" --out-dir "$OUT/ranks/$name" --timeout 900 -- "$@"
}
star() { "${STAR[@]}" up --replace "$@"; }

"$PYTHON" - > "$OUT/meta.json" <<EOF
import json, os, platform, subprocess, time
import torch
code = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True)
print(json.dumps({"started": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "code": code or "unknown",
                  "code_dirty": bool(dirty.stdout.strip()) if dirty.returncode == 0 else None,
                  "nodes": $NODES, "cpus": os.cpu_count(), "kernel": platform.release(), "torch": torch.__version__,
                  "python": platform.python_version()}))
EOF
say "network smoke test: $NODES nodes; code $(git rev-parse --short HEAD 2>/dev/null || echo unknown); $(nproc) processors; $(uname -r)"
"${STAR[@]}" down > /dev/null 2>&1          # never test on a star left from an earlier session

MATRIX=(python3 scripts/net_matrix.py --emulated "$NODES")
run star        star --nodes "$NODES"
run ping        "${MATRIX[@]}" --tests ping --ping-count 10 --ping-interval 0.05 --out "$OUT/ping.json" --label smoke
run links       "${MATRIX[@]}" --tests pairs --seconds 3 --out "$OUT/links.json" --label smoke
run incast      "${MATRIX[@]}" --tests incast --seconds 3 --out "$OUT/incast.json" --label smoke
run netbench-p2 "${STAR[@]}" run --world 2 --out-dir "$OUT/ranks/netbench-p2" --timeout 900 -- \
  "$PYTHON" -m nhdp_gnn.netbench --ops pingpong all_reduce broadcast --sizes 8 1024 65536 1048576 4194304 \
    --budget 0.1 --out "$OUT/netbench-p2.json" --label smoke
run netbench-pN ranks "netbench-p$NODES" "$PYTHON" -m nhdp_gnn.netbench --ops all_reduce broadcast all_to_all \
    --sizes 1048576 4194304 --budget 0.1 --out "$OUT/netbench-p$NODES.json" --label smoke
run replay      ranks replay "$PYTHON" -m nhdp_gnn.netreplay --plan-from results/net_traffic/traffic.json \
    --datasets cora --steps 5 --warmup 1 --counter-steps 2 --out "$OUT/replay-p$NODES.json" --label smoke
TRAIN=(--dataset cora --num_parts "$NODES" --partition random --epochs 6 --eval_every 3 --patience 100
       --diagnostics false --layer_profile false --save_curves false --threads 1)
run train-halo  ranks train-halo "$PYTHON" -m nhdp_gnn.distributed "${TRAIN[@]}" --model gcn --cut_edges halo \
    --out_dir "$OUT/train-halo"
run train-nhdp  ranks train-nhdp "$PYTHON" -m nhdp_gnn.distributed "${TRAIN[@]}" --model nhdp --cut_edges drop \
    --nhdp_max_iter 20 --out_dir "$OUT/train-nhdp"
if want slow-link; then
  "${STAR[@]}" link --node 1 --rate 100mbit > "$LOGS/slow-link-set.out" 2>&1
  run slow-link ranks slow-link "$PYTHON" -m nhdp_gnn.netbench --ops all_reduce --sizes 4194304 --budget 1 \
      --out "$OUT/netbench-p$NODES-slow.json" --label "smoke, node 1 at 100 Mbit/s"
  "${STAR[@]}" link --node 1 --rate 1gbit >> "$LOGS/slow-link-set.out" 2>&1
fi
LONG=("$PYTHON" -m nhdp_gnn.netbench --ops all_reduce --sizes 4194304 --budget 600 --min-iters 100000
      --max-iters 100000 --timeout-min 0.5 --out "$OUT/never-written.json")
run killed-rank python3 scripts/net_fault.py --state "$OUT/star.json" --world "$NODES" --fault kill \
    --victim $((NODES - 1)) --after 8 --limit 240 --out "$OUT/killed-rank.json" -- "${LONG[@]}"
run link-down   python3 scripts/net_fault.py --state "$OUT/star.json" --world "$NODES" --fault link-down \
    --victim $((NODES - 1)) --after 8 --limit 240 --out "$OUT/link-down.json" -- "${LONG[@]}"
if want delay; then
  if star --nodes 2 --delay-us "$DELAY_US" > "$LOGS/delay-star.out" 2> "$LOGS/delay-star.err"; then
    run delay python3 scripts/net_matrix.py --emulated 2 --tests ping --ping-count 10 --ping-interval 0.05 \
        --out "$OUT/delay.json" --label "smoke, ${DELAY_US} us per hop"
  else
    tail -1 "$LOGS/delay-star.err" > "$OUT/delay.skip"
    run delay true
  fi
fi
"${STAR[@]}" down > /dev/null 2>&1
run teardown true

"${CHECK[@]}" report > "$LOGS/report.out" 2>> "$LOGS/net_smoke.err"; status=$?
cat "$LOGS/report.out"
"$PYTHON" - "$OUT" "$LOGS" "$OUTPUTS" <<'EOF'
import sys, zipfile
from pathlib import Path
out, logs, outputs = map(Path, sys.argv[1:])
records = sorted(p for p in out.rglob("*") if p.is_file() and "ranks" not in p.parts)
for name, extra in (("minimal", []), ("full", sorted(p for p in logs.rglob("*") if p.is_file())
                                       + sorted(p for p in (out / "ranks").rglob("*") if p.is_file()))):
    files = list(dict.fromkeys(records + extra))

    def arc(p: Path) -> str:
        for base, tag in ((out, "records"), (logs, "logs")):
            if base in p.parents:
                return f"{tag}/{p.relative_to(base)}"
        return p.name
    with zipfile.ZipFile(outputs / f"{name}.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, arc(p))
    print(f"wrote {outputs / (name + '.zip')}: {len(files)} files")
EOF
say "network smoke test finished; report in $OUT/report.md"
exit $status
