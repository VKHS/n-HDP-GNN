#!/usr/bin/env bash
# The network smoke test: does every networking part of the repository work, end to end, on an emulated copy of the
# testbed's star (scripts/emulate_star.py)? About five minutes on one Linux machine. Every step's records are checked
# by scripts/net_smoke_check.py, which also says where each criterion comes from (docs/NETWORK.md, "The smoke test").
#
#   ./scripts/net_smoke.sh                        # in the environment where the repository is installed; asks for the
#                                                 # sudo password, because network namespaces need root
#   NODES=6 ./scripts/net_smoke.sh                # six emulated nodes instead of four
#   RUNS=5 ./scripts/net_smoke.sh                 # five times: how often did every check pass, and what range did it find
#   ONLY=incast ./scripts/net_smoke.sh            # one step, with the steps it needs
#   tail -f logs/net_smoke/net_smoke.out          # follow it from another terminal
#
# `sudo ./scripts/net_smoke.sh` does the same: the script looks up the Python of the shell that called sudo. Only the
# commands that need it run as root (ip, tc, the emulator); the programs under test run as you, and every file they
# leave belongs to you. Nothing of the machine is changed: no interface, address, firewall rule or setting.
#
# Steps (logs in LOGS/<step>.out and .err, records in OUT):
#   star            build the star: one namespace per node and one for the switch, the plan's addresses, 1 Gbit/s links
#   ping            every pair answers every ping                                           (scripts/net_matrix.py)
#   links           every link alone carries 1 Gbit/s Ethernet's goodput, and no more
#   incast          NODES-1 senders into one port: the port stays full, never above its line, and no sender starves
#   netbench-p2     ping-pong, all-reduce and broadcast between two nodes, 8 B to 4 MiB: every byte accounted for, the
#                   start-up and the rate                                                    (nhdp_gnn.netbench)
#   netbench-pN     all-reduce, broadcast and all-to-all on every node: gloo's algorithms, to the byte
#   replay          the traffic of every arm of the communication study on Cora, to the byte (nhdp_gnn.netreplay)
#   train-halo      GCN with a halo trained across the nodes: every byte accounted for, the same weights bit for bit as
#   train-nhdp      over loopback, the bytes per step of the study; and the same for n-HDP-GNN  (nhdp_gnn.distributed)
#   slow-link       one node's link at 100 Mbit/s sets the pace of the ring all-reduce
#   killed-rank     one rank killed while n-HDP-GNN trains: the others stop at once with an error (scripts/net_fault.py)
#   link-down       one cable pulled while GCN with a halo trains: every rank stops when gloo's time limit runs out
#   delay           a fixed delay per hop adds four hops to a round trip (skipped without the kernel's netem)
#   control-*       the test of the tests: a link at half rate, a pulled cable, a second program's traffic, a job that
#                   dies at the start. The check in question must fail on each
#   teardown        nothing of the star is left
# At the end: OUT/report.md and report.json, OUTPUTS/minimal.zip (records and report) and OUTPUTS/full.zip (with every
# log). Exit status: 0 when every check passed, 1 when one failed, 2 when the test could not start (it says why).
#
# Environment (default in brackets):
#   PYTHON   the Python in which the repository is installed [the python3 of the calling shell, then .venv, venv]
#   NODES    emulated nodes and ranks, 3 or more, 0.5 GB of memory each [4];  RUNS [1];  ONLY  part of a step's name [every step]
#   OUT, LOGS, OUTPUTS  [runs/net/smoke, logs/net_smoke, outputs/net_smoke];  DELAY_US [250]
#   NHDP_STAR  the star's name, so that it can stand beside another one [nhdps]
set -uo pipefail
TITLE="The network smoke test"
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SELF=$REPO/scripts/net_smoke.sh
cd "$REPO" || exit 2
source scripts/net_common.sh                                    # stop, as_user, own, find_python, become_root, tool

OPTIONS=(NODES RUNS ONLY DELAY_US OUT LOGS OUTPUTS NHDP_STAR)
caller_options "${OPTIONS[@]}"
NODES=${NODES:-4} RUNS=${RUNS:-1} ONLY=${ONLY:-} DELAY_US=${DELAY_US:-250}
OUT=${OUT:-runs/net/smoke} LOGS=${LOGS:-logs/net_smoke} OUTPUTS=${OUTPUTS-outputs/net_smoke}
export NHDP_STAR=${NHDP_STAR:-nhdps}
STEPS="star ping links incast netbench-p2 netbench-pN replay train-halo train-nhdp slow-link killed-rank link-down delay"
STEPS+=" control-half-rate control-pulled-cable control-stray-traffic control-dead-job teardown"
MB_PER_RANK=500                                                 # a training rank on Cora: PyTorch and the graph

# --- everything it needs, before anything is built -------------------------------------------------------------------
[[ $NODES =~ ^[0-9]+$ ]] && (( NODES >= 3 )) || stop "NODES must be 3 or more, not '$NODES'."
[[ $RUNS =~ ^[0-9]+$ ]] && (( RUNS >= 1 )) || stop "RUNS must be 1 or more, not '$RUNS'."
[[ " $STEPS " == *"$ONLY"* ]] || stop "ONLY=$ONLY names no step. The steps are:" "$STEPS"
[[ $NHDP_STAR =~ ^[a-z]{1,8}$ ]] || stop "NHDP_STAR must be 1 to 8 lower-case letters, not '$NHDP_STAR'."
find_programs ip tc ss ethtool iperf3 ping setpriv
find_python
if [[ ! $ONLY =~ ^(star|ping|links|incast|delay|teardown)$ ]]; then                    # steps without ranks need none
  need=$(( NODES * MB_PER_RANK )) free=$(awk '/^MemAvailable:/ {print int($2 / 1024)}' /proc/meminfo)
  (( free >= need )) || PROBLEMS+=("$NODES ranks need about $need MB of free memory, $MB_PER_RANK MB each; this machine has $free MB"
                                   "free now. Close other programs or take fewer nodes: NODES=3 ./scripts/net_smoke.sh")
fi
if [[ -n $(ls -A "$OUT" 2> /dev/null) && ! -e $OUT/meta.json && ! -e $OUT/run1 ]]; then
  PROBLEMS+=("OUT=$OUT is not empty and was not made by this script; it would be deleted. Choose another folder.")
fi
for d in "$OUT" "$LOGS" ${OUTPUTS:+"$OUTPUTS"}; do             # can it write there, now and as root?
  while [[ ! -e $d ]]; do d=$(dirname "$d"); done
  ( : > "$d/.nhdp-net-smoke" ) 2> /dev/null && rm -f "$d/.nhdp-net-smoke" && continue
  (( ROOT )) || [[ $(stat -c %u "$d") != 0 ]] || continue      # a folder of root: root will write there and give it back
  PROBLEMS+=("$(id -un) cannot write to $d. If this is a network home directory, put the results on a local disk:"
             "OUT=/tmp/net_smoke/records LOGS=/tmp/net_smoke/logs OUTPUTS=/tmp/net_smoke/outputs ./scripts/net_smoke.sh")
  break
done
if (( ROOT )) && [[ -z ${NHDP_SMOKE_CHILD:-} ]]; then
  mkdir -p /run/lock && exec 9> "/run/lock/$NHDP_STAR.lock" && flock -n 9 \
    || PROBLEMS+=("Another network smoke test is running on this machine (star $NHDP_STAR). Wait for it, or give this one"
                  "another name: NHDP_STAR=second ./scripts/net_smoke.sh")
fi
(( ${#PROBLEMS[@]} == 0 )) || stop "${PROBLEMS[@]}"
(( ROOT )) || become_root "${OPTIONS[@]}"                       # everything is there: once more, as root
META="${META%\}}, \"nodes\": $NODES}"

checker() { "${tool[@]}" scripts/net_smoke_check.py "$@"; }

# --- RUNS > 1: this script, that many times ----------------------------------------------------------------------------
pack() {      # pack: the records and reports in minimal.zip, everything in full.zip
  [[ -n $OUTPUTS ]] || return 0
  own "$OUTPUTS"
  "${tool[@]}" - "$OUT" "$LOGS" "$OUTPUTS" <<'PY'
import sys, zipfile
from pathlib import Path
out, logs, outputs = map(Path, sys.argv[1:])
every = [("records", out, p) for p in sorted(out.rglob("*")) if p.is_file()]
records = [x for x in every if "ranks" not in x[2].relative_to(out).parts]
for name, files in (("minimal", records), ("full", every + [("logs", logs, p) for p in sorted(logs.rglob("*")) if p.is_file()])):
    with zipfile.ZipFile(outputs / f"{name}.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for tag, base, p in files:
            z.write(p, f"{tag}/{p.relative_to(base)}")
    print(f"wrote {outputs / (name + '.zip')}: {len(files)} files")
PY
  own "$OUTPUTS"
}
if (( RUNS > 1 )); then
  rm -rf "$OUT" "$LOGS"/run[0-9]*; own "$OUT"; own "$LOGS"
  exec 3>&1
  exec > >(tee "$LOGS/net_smoke.out" >&3) 2>&1; TEE_OUT=$!
  trap 'trap "" INT TERM HUP; kill -TERM "$CHILD" 2> /dev/null; wait "$CHILD"; own "$OUT"; own "$LOGS"; exit 130' INT TERM HUP
  trap : PIPE
  for (( k = 1; k <= RUNS; k++ )); do
    echo "=== run $k of $RUNS"
    NHDP_SMOKE_CHILD=1 PYTHON=$PYTHON NODES=$NODES RUNS=1 ONLY=$ONLY DELAY_US=$DELAY_US OUT=$OUT/run$k LOGS=$LOGS/run$k \
      OUTPUTS='' "$SELF" &
    CHILD=$!
    wait "$CHILD"
  done
  checker repeat --out "$OUT"; status=$?
  own "$OUT"; own "$LOGS"
  pack
  echo "how often every check passed and the range it found: $OUT/repeat.md"
  exec >&3 2>&1
  wait "$TEE_OUT"
  exit "$status"
fi

# --- one run -------------------------------------------------------------------------------------------------------------
rm -rf "$OUT"; own "$OUT"; own "$LOGS"
mkdir -p "$OUT/ranks" "$OUT/controls"; echo "$META" > "$OUT/meta.json"; own "$OUT"
exec 3>&1 4>&2
exec > >(tee "$LOGS/net_smoke.out" >&3); TEE_OUT=$!
exec 2> >(tee "$LOGS/net_smoke.err" >&4); TEE_ERR=$!
say() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"; }
STAR=("${tool[@]}" scripts/emulate_star.py --state "$OUT/star.json")
family() { local p; for p in $(pgrep -P "$1"); do family "$p"; done; echo "$1"; }      # a process and all it started
CHILD=''      # the running step: started in the background and waited for, so that a signal is answered at once
clean_up() {  # also when interrupted: no star, no process and no file of root is left
  trap '' INT TERM HUP
  "${STAR[@]}" down > /dev/null 2>&1
  if [[ -n $CHILD ]]; then                                      # what still runs outside the star, such as a loopback run
    for sig in TERM KILL; do
      mapfile -t left < <(family "$CHILD")
      kill -"$sig" "${left[@]}" 2> /dev/null
      for (( i = 0; i < 20; i++ )); do kill -0 "${left[@]}" 2> /dev/null || break; sleep 0.1; done
    done
  fi
  rm -f /tmp/"$NHDP_STAR"-iperf3-*.pid
  own "$OUT"; own "$LOGS"
}
trap clean_up EXIT
trap 'exit 130' INT TERM HUP
trap : PIPE                                                     # a closed terminal must not end it before clean_up

wanted() {    # wanted STEP: is STEP to run? The star always; with ONLY, the steps it names and those they need
  [[ -z $ONLY || $1 == *"$ONLY"* || $1 == star || $1 == teardown ]] && return 0
  [[ $1 == ping && ( netbench-p2 == *"$ONLY"* || delay == *"$ONLY"* ) ]] && return 0
  [[ $1 == links && netbench-p2 == *"$ONLY"* ]]
}
for s in $STEPS dataset; do rm -f "$LOGS/$s.out" "$LOGS/$s.err" "$LOGS/$s-set.out"; done     # of earlier runs

check() {     # check NAME DIR STATUS OPTIONS...: the checks of step NAME on the records in DIR
  local name=$1 dir=$2 status=$3; shift 3
  checker "$name" --out "$dir" --nodes "$NODES" --status "$status" --delay-us "$DELAY_US" --time-limit "$LIMIT_S" "$@"
}
finish() {    # finish NAME T0 STATUS: check what the step left and say how it went
  local name=$1 t0=$2 verdict
  check "$name" "$OUT" "$3" --log "$LOGS/$name.err" | sed 's/^/    /'
  verdict=${PIPESTATUS[0]}
  say "done $name in $((SECONDS - t0)) s$( (( verdict == 0 )) || echo "; a check FAILED, see $LOGS/$name.err")"
  return "$verdict"
}
run() {       # run NAME COMMAND...: COMMAND with its output in LOGS/NAME.out and .err; its exit status
  local name=$1 status; shift
  "$@" > "$LOGS/$name.out" 2> "$LOGS/$name.err" &
  CHILD=$!
  wait "$CHILD"; status=$?
  CHILD=''
  return "$status"
}
step() {      # step NAME COMMAND...: run COMMAND, keep its output, check what it left
  local name=$1 t0=$SECONDS status=0; shift
  wanted "$name" || return 0
  say "start $name"
  run "$name" "$@" || status=$?
  finish "$name" "$t0" "$status"
}
control() {   # control NAME STEP COMMAND...: STEP's command on a network broken on purpose; STEP's check must fail
  local name=$1 of=$2 t0=$SECONDS status=0; shift 2
  wanted "$name" || return 0
  say "start $name"
  own "$OUT/controls/$name"
  run "$name" "$@" || status=$?
  check "$of" "$OUT/controls/$name" "$status" --log "$LOGS/$name.err" >> "$LOGS/$name.out" 2>> "$LOGS/$name.err"
  finish "$name" "$t0" 0
}
ranks() {     # ranks WORLD NAME COMMAND...: one process of the user per node
  local world=$1 name=$2; shift 2
  "${STAR[@]}" run --world "$world" --user "$RUN_AS" --out-dir "$OUT/ranks/$name" --timeout 900 -- "$@"
}
matrix() { "${tool[@]}" scripts/net_matrix.py --emulated "$NODES" --label "smoke test" "$@"; }
link() { "${STAR[@]}" link "$@"; }
LIMIT_S=30 LIMIT_MIN=0.5    # gloo's time limit in the fault steps, in seconds and in minutes

say "network smoke test, $NODES nodes, code $(sed -n 's/.*"code": "\([^"]*\)".*/\1/p' <<< "$META"), $(nproc) processors, $(uname -r)"
# the datasets come before the star: nothing inside it reaches the internet
DATA=(--dataset cora)
if ! as_user "$PYTHON" -W ignore -c 'from nhdp_gnn.data import load_dataset; load_dataset("cora", "data")' \
    > "$LOGS/dataset.out" 2> "$LOGS/dataset.err"; then
  DATA=(--dataset synthetic)
  say "Cora is not in data/ and could not be downloaded ($(tail -1 "$LOGS/dataset.err" | cut -c1-160)); the training steps use a planted graph instead"
fi

if ! step star "${STAR[@]}" up --replace --nodes "$NODES" --congestion cubic; then
  say "without the star nothing else can run"
  checker report --out "$OUT"; exit 1
fi
step ping        matrix --tests ping --ping-count 20 --ping-interval 0.05 --out "$OUT/ping.json"
step links       matrix --tests pairs --seconds 3 --out "$OUT/links.json"
step incast      matrix --tests incast --seconds 4 --out "$OUT/incast.json"
BENCH=("$PYTHON" -m nhdp_gnn.netbench --budget 0.1 --label "smoke test")
step netbench-p2 ranks 2 netbench-p2 "${BENCH[@]}" --ops pingpong all_reduce broadcast \
  --sizes 8 1024 65536 1048576 4194304 --out "$OUT/netbench-p2.json"
step netbench-pN ranks "$NODES" "netbench-p$NODES" "${BENCH[@]}" --ops all_reduce broadcast all_to_all \
  --sizes 8 1024 65536 1048576 4194304 --out "$OUT/netbench-p$NODES.json"
step replay      ranks "$NODES" replay "$PYTHON" -m nhdp_gnn.netreplay --plan-from results/net_traffic/traffic.json \
  --datasets cora --steps 5 --warmup 1 --counter-steps 3 --out "$OUT/replay-p$NODES.json" --label "smoke test"

TRAIN=("${DATA[@]}" --num_parts "$NODES" --partition random --norm layer --threads 1
       --diagnostics false --layer_profile false --save_curves false)
LOOPBACK='import sys
from nhdp_gnn.config import parse_args
from nhdp_gnn.distributed import spawn_local
cfg = parse_args(sys.argv[1:])
spawn_local(cfg, world=cfg.num_parts)'
train() {     # train NAME OPTIONS...: one training over the star, and the same over loopback, the reference
  local name=$1; shift
  local options=("${TRAIN[@]}" --epochs 20 --eval_every 5 --patience 1000 "$@")
  ranks "$NODES" "$name" "$PYTHON" -m nhdp_gnn.distributed "${options[@]}" --out_dir "$OUT/$name" || return
  as_user env GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 "$PYTHON" -W ignore -c "$LOOPBACK" "${options[@]}" \
    --out_dir "$OUT/$name-loopback"
}
step train-halo  train train-halo --model gcn --cut_edges halo
step train-nhdp  train train-nhdp --model nhdp --cut_edges drop --nhdp_max_iter 20

if wanted slow-link; then
  link --node 1 --rate 100mbit > "$LOGS/slow-link-set.out" 2>&1
  slow() {
    ranks "$NODES" slow-link "${BENCH[@]}" --ops all_reduce --sizes 4194304 --budget 1 --out "$OUT/slow-link.json"
    local status=$?
    link --node 1 --rate 1gbit && return "$status"
  }
  step slow-link slow
fi

fault() {     # fault NAME KIND OPTIONS...: strike the last node while a training without end is at work
  local name=$1 kind=$2; shift 2
  "${tool[@]}" scripts/net_fault.py --state "$OUT/star.json" --world "$NODES" --victim $((NODES - 1)) --fault "$kind" \
    --user "$RUN_AS" --limit 240 --ranks-dir "$OUT/ranks/$name" --out "$OUT/$name.json" -- \
    "$PYTHON" -m nhdp_gnn.distributed "${TRAIN[@]}" --epochs 1000000 --eval_every 1000 --patience 1000000 \
    --net_timeout_min "$LIMIT_MIN" --out_dir "$OUT/ranks/$name" "$@"
}
step killed-rank fault killed-rank kill --model nhdp --cut_edges drop --nhdp_max_iter 20
step link-down   fault link-down link-down --model gcn --cut_edges halo

# the test of the tests
if wanted control-half-rate; then
  link --node 1 --rate 500mbit > "$LOGS/control-half-rate-set.out" 2>&1
  control control-half-rate links matrix --tests pairs --seconds 1 --out "$OUT/controls/control-half-rate/links.json"
  link --node 1 --rate 1gbit >> "$LOGS/control-half-rate-set.out" 2>&1
fi
if wanted control-pulled-cable; then
  link --node 1 --down > "$LOGS/control-pulled-cable-set.out" 2>&1
  control control-pulled-cable ping matrix --tests ping --ping-count 2 --out "$OUT/controls/control-pulled-cable/ping.json"
  link --node 1 --up >> "$LOGS/control-pulled-cable-set.out" 2>&1
fi
if wanted control-stray-traffic; then
  ip netns exec "${NHDP_STAR}n0" ping -q -i 0.002 -s 1200 192.168.100.12 > "$LOGS/control-stray-traffic-set.out" 2>&1 &
  stray=$!
  control control-stray-traffic netbench-p2 ranks 2 control-stray-traffic "${BENCH[@]}" --ops all_reduce \
    --sizes 1048576 4194304 --out "$OUT/controls/control-stray-traffic/netbench-p2.json"
  kill "$stray"; wait "$stray" 2> /dev/null
fi
control control-dead-job killed-rank "${tool[@]}" scripts/net_fault.py --state "$OUT/star.json" --world "$NODES" \
  --victim 1 --fault kill --user "$RUN_AS" --ranks-dir "$OUT/ranks/control-dead-job" \
  --out "$OUT/controls/control-dead-job/killed-rank.json" -- "$PYTHON" -c 'raise RuntimeError("this job never starts")'

if wanted delay; then
  delayed() {
    if ! "${STAR[@]}" up --replace --nodes 2 --congestion cubic --delay-us "$DELAY_US"; then
      grep -q "needs the netem qdisc" "$LOGS/delay.err" || return 1            # any other reason is a failure
      echo "this kernel has no netem qdisc (Ubuntu: linux-modules-extra-$(uname -r))" > "$OUT/delay.skip"
      return 0
    fi
    "${tool[@]}" scripts/net_matrix.py --emulated 2 --tests ping --ping-count 20 --ping-interval 0.05 \
      --label "smoke test, $DELAY_US us per hop" --out "$OUT/delay.json"
  }
  step delay delayed
fi
step teardown "${STAR[@]}" down

checker report --out "$OUT"; status=$?
own "$OUT"; own "$LOGS"
pack
say "network smoke test finished in $((SECONDS / 60)) min $((SECONDS % 60)) s; every check: $OUT/report.md"
exec >&3 2>&4                                                   # let both logs take their last lines
wait "$TEE_OUT" "$TEE_ERR"
exit "$status"
