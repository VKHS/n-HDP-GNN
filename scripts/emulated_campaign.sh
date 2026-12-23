#!/usr/bin/env bash
# The network study on an emulated copy of the testbed, on one Linux machine, in one file: the emulated star of
# scripts/emulate_star.py (14 nodes, 1 Gbit/s links with Ethernet's framing overhead, one switch), every measurement
# in order, and at the end two zip files. What the emulation does and does not stand for is in docs/NETWORK.md ("The
# emulated star").
#
#   ./scripts/emulated_campaign.sh                      # everything (about 20 minutes on two processors); run it in the
#                                                       # environment where the repository is installed. It asks for the
#                                                       # sudo password, because network namespaces need root
#   ONLY=netbench ./scripts/emulated_campaign.sh        # only the steps whose id contains ONLY
#   tail -f logs/emulated/campaign.out                  # follow it from another terminal
#
# As in scripts/net_smoke.sh, only what needs root runs as root: the ranks run as you, in the Python of your shell, and
# every file they leave belongs to you.
#
# Steps (each id names its logs: logs/emulated/<id>.out and .err; its record goes to OUT):
#   e0-calibration-b<B>   two nodes, token bucket of B frames: TCP goodput of one connection, both directions
#   e1-matrix-p14         14 nodes: ping between every pair, every link alone, all links at once
#   e2-incast-limit<L>    14 nodes whose switch ports queue L frames (16, 64, 256, 1000): 13 nodes into one, starting
#                         together
#   e3-netbench-p2        the collectives between two nodes, 8 B to 16 MiB: the times are those of an emulated link
#   e4-netbench-p<p>      the collectives at 4, 8 and 14 nodes, at five sizes: the bytes on the wire per call (with
#                         more ranks than processors the times are the processors', see docs/NETWORK.md)
#   e5-traffic            scripts/net_traffic.py: the traffic of every run of the communication study, checked
#   e6-replay-p<p>        nhdp_gnn.netreplay at 2, 4, 8 and 14 nodes: every arm of the study, and stage B
#   e7-connections        the TCP connections every node holds during a 14-node replay
#   e9-outputs            OUTPUTS/minimal.zip (records) and OUTPUTS/full.zip (records and logs)
# Every build of the star keeps its state (settings, TCP settings, kernel, processors) in OUT/stars/<build>.json.
#
# Environment (default in brackets):
#   PYTHON       the Python in which the repository is installed [the python3 of the calling shell, then .venv, venv]
#   OUT, LOGS, OUTPUTS  [runs/net/emulated, logs/emulated, outputs/emulated]
#   TRAFFIC_OUT  where e5 writes the traffic [results/net_traffic]
#   CONGESTION   TCP congestion control of the nodes [cubic, Ubuntu's default]
#   ONLY         run only the steps whose id contains this text [""]
# A step whose record exists is not repeated; a step that fails is recorded in LOGS/steps.tsv and the next one runs.
set -uo pipefail

TITLE="The emulated campaign"
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SELF=$REPO/scripts/emulated_campaign.sh
cd "$REPO" || exit 2
source scripts/net_common.sh                 # stop, as_user, own, find_python, become_root, tool
OPTIONS=(OUT LOGS OUTPUTS TRAFFIC_OUT CONGESTION ONLY)
caller_options "${OPTIONS[@]}"
OUT=${OUT:-runs/net/emulated}
LOGS=${LOGS:-logs/emulated}
OUTPUTS=${OUTPUTS:-outputs/emulated}
TRAFFIC_OUT=${TRAFFIC_OUT:-results/net_traffic}
CONGESTION=${CONGESTION:-cubic}
ONLY=${ONLY:-""}
find_programs ip tc ss ethtool iperf3 ping setpriv
find_python
(( ${#PROBLEMS[@]} == 0 )) || stop "${PROBLEMS[@]}"
(( ROOT )) || become_root "${OPTIONS[@]}"
STAR=("${tool[@]}" scripts/emulate_star.py --state "$OUT/star.json")
give_back() { local d; for d in "$OUT" "$LOGS" "$OUTPUTS" "$TRAFFIC_OUT"; do own "$d"; done; }
give_back
STEPS_TSV="$LOGS/steps.tsv"
[[ -f "$STEPS_TSV" ]] || printf 'time\tid\tstatus\tseconds\trecord\n' > "$STEPS_TSV"
exec > >(tee -a "$LOGS/campaign.out") 2> >(tee -a "$LOGS/campaign.err" >&2)
say() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"; }
record() { printf '%s\t%s\t%s\t%s\t%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$1" "$2" "$3" "$4" >> "$STEPS_TSV"; }
trap '"${STAR[@]}" down > /dev/null 2>&1; give_back' EXIT
trap 'exit 130' INT TERM HUP
trap : PIPE

# step ID RECORD COMMAND...: run COMMAND unless RECORD exists; logs in LOGS/ID.out and .err
step() {
  local id=$1 rec=$2; shift 2
  [[ -n "$ONLY" && "$id" != *"$ONLY"* ]] && return 0
  if [[ -f "$rec" ]]; then say "done already: $id ($rec)"; return 0; fi
  say "start $id"
  local t0=$SECONDS status=0
  "$@" > "$LOGS/$id.out" 2> "$LOGS/$id.err" || status=$?
  if (( status == 0 )) && [[ -f "$rec" ]]; then
    say "ok $id in $((SECONDS - t0))s -> $rec"; record "$id" ok $((SECONDS - t0)) "$(basename "$rec")"
  else
    say "FAILED $id (exit $status); see $LOGS/$id.err"; record "$id" failed $((SECONDS - t0)) -
  fi
}

star() {   # star BUILD NODES [more emulate_star.py up options]: (re)build the emulated star; nothing runs without it
  local build=$1; shift
  if ! "${STAR[@]}" up --replace --congestion "$CONGESTION" --nodes "$@" >> "$LOGS/star.out" 2>> "$LOGS/star.err"; then
    say "FAILED to build the emulated star ($*); see $LOGS/star.err"; record "star $build" failed 0 -; exit 1
  fi
  mkdir -p "$OUT/stars" && cp "$OUT/star.json" "$OUT/stars/$build.json"
  say "emulated star $build: $(tail -1 "$LOGS/star.out")"
}

ranks() {  # ranks ID WORLD MODULE ARGS...: one process per node under emulate_star.py run
  local id=$1 world=$2 module=$3; shift 3
  "${STAR[@]}" run --world "$world" --user "$RUN_AS" --out-dir "$OUT/ranks/$id" --timeout 3600 -- \
    "$PYTHON" -m "$module" "$@"
}

say "emulated campaign: code $(git rev-parse --short HEAD 2>/dev/null || echo unknown); $(nproc) processors; $(uname -r)"
"${STAR[@]}" down > /dev/null 2>&1          # never measure on a star left from an earlier session

# --- e0: the emulated link alone, for four token buckets -------------------------------------------------------
for b in 8 16 32 64; do
  if [[ -z "$ONLY" || "e0-calibration-b$b" == *"$ONLY"* ]] && [[ ! -f "$OUT/calibration-b$b.json" ]]; then
    star "p2-bucket$b" 2 --burst "$b"
    step "e0-calibration-b$b" "$OUT/calibration-b$b.json" \
      "${tool[@]}" scripts/net_matrix.py --emulated 2 --tests pairs --pairs all --seconds 5 \
        --out "$OUT/calibration-b$b.json" --label "emulated 1 Gbit/s, bucket $b frames"
  fi
done

# --- e1, e3-e7: the 14-node star ------------------------------------------------------------------------------
star p14 14
step e1-matrix-p14 "$OUT/matrix-p14.json" \
  "${tool[@]}" scripts/net_matrix.py --emulated 14 --tests ping pairs ring --ping-interval 0.05 --out "$OUT/matrix-p14.json" \
    --label "emulated 1 Gbit/s star, 14 nodes, ports of 1000 frames"
step e3-netbench-p2 "$OUT/netbench-p2.json" \
  ranks e3-netbench-p2 2 nhdp_gnn.netbench --out "$OUT/netbench-p2.json" --label "emulated 1 Gbit/s star"
for p in 4 8 14; do
  step "e4-netbench-p$p" "$OUT/netbench-p$p.json" \
    ranks "e4-netbench-p$p" "$p" nhdp_gnn.netbench --out "$OUT/netbench-p$p.json" \
      --ops all_reduce broadcast all_to_all --sizes 8 1024 65536 1048576 4194304 \
      --budget 0.05 --min-iters 5 --max-iters 20 --label "emulated 1 Gbit/s star"
done
step e5-traffic "$TRAFFIC_OUT/traffic.json" as_user "$PYTHON" scripts/net_traffic.py --out "$TRAFFIC_OUT"
for p in 2 4 8 14; do
  step "e6-replay-p$p" "$OUT/replay-p$p.json" \
    ranks "e6-replay-p$p" "$p" nhdp_gnn.netreplay --plan-from "$TRAFFIC_OUT/traffic.json" \
      --out "$OUT/replay-p$p.json" --steps 30 --counter-steps 3 --label "emulated 1 Gbit/s star"
done

connections() {   # the established TCP connections of every node, sampled every half second during a replay
  local out=$1 samples="$OUT/connections.tsv"
  : > "$samples"
  ranks e7-connections 14 nhdp_gnn.netreplay --plan-from "$TRAFFIC_OUT/traffic.json" --datasets cora \
    --out "$OUT/ranks/e7-connections/replay.json" --steps 20 --counter-steps 1 &
  local pid=$!
  while kill -0 "$pid" 2> /dev/null; do
    for i in $(seq 0 13); do
      printf '%s\t%s\n' "$i" "$(ip netns exec "nhdpn$i" ss -Htn state established 2> /dev/null | wc -l)" >> "$samples"
    done
    sleep 0.5
  done
  wait "$pid" || return 1
  "${tool[@]}" - "$samples" "$out" <<'PY'
import json, sys
peak = {}
for line in open(sys.argv[1]):
    node, n = line.split()
    peak[int(node)] = max(peak.get(int(node), 0), int(n))
json.dump({"nodes": 14, "max_established_tcp_per_node": [peak.get(i, 0) for i in range(14)],
           "note": "sampled every 0.5 s with `ss -Htn state established` in each node's namespace during a replay"},
          open(sys.argv[2], "w"), indent=1)
PY
}
step e7-connections "$OUT/connections-p14.json" connections "$OUT/connections-p14.json"

# --- e2: incast with shallower switch buffers -----------------------------------------------------------------------
for limit in 16 64 256 1000; do
  if [[ -z "$ONLY" || "e2-incast-limit$limit" == *"$ONLY"* ]] && [[ ! -f "$OUT/incast-limit$limit.json" ]]; then
    star "p14-limit$limit" 14 --limit "$limit"
    step "e2-incast-limit$limit" "$OUT/incast-limit$limit.json" \
      "${tool[@]}" scripts/net_matrix.py --emulated 14 --tests incast --seconds 5 --out "$OUT/incast-limit$limit.json" \
        --label "emulated 1 Gbit/s star, 14 nodes, ports of $limit frames"
  fi
done
"${STAR[@]}" down > /dev/null 2>&1

# --- e9: the two zip files ------------------------------------------------------------------------------------------
say "start e9-outputs"
"${tool[@]}" - "$OUT" "$LOGS" "$OUTPUTS" "$TRAFFIC_OUT" <<'PY'
import hashlib, json, sys, zipfile
from pathlib import Path
out, logs, outputs, traffic = map(Path, sys.argv[1:])
records = sorted(out.glob("*.json")) + sorted(out.glob("stars/*.json")) + sorted(traffic.glob("*"))
qdisc = sorted(out.glob("ranks/*/qdisc.json"))
for name, extra in (("minimal", []), ("full", sorted(p for p in logs.rglob("*") if p.is_file())
                                       + sorted(p for p in out.glob("ranks/*/*") if p.is_file()))):
    files = list(dict.fromkeys(records + qdisc + extra))      # each file once
    manifest = [{"path": str(p), "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                for p in files]
    with zipfile.ZipFile(outputs / f"{name}.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, f"emulated-{name}/{p}")
        z.writestr(f"emulated-{name}/MANIFEST.json", json.dumps(manifest, indent=1))
    print(f"wrote {outputs / (name + '.zip')}: {len(files)} files")
PY
failed=$(awk -F'\t' 'NR > 1 { last[$2] = $3 } END { n = 0; for (k in last) if (last[k] == "failed") n++; print n }' "$STEPS_TSV")
say "emulated campaign finished: $failed step(s) failed at their last attempt ($STEPS_TSV)"
(( failed == 0 ))
