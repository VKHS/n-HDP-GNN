#!/usr/bin/env bash
# The cluster campaign of Tables 9-12 in one file: the inventory of the machines, the cluster check, then every
# scaling run, one after the other, and at the end two zip files. Run it again after an interruption and it goes on
# where it stopped: a step whose result file exists is not repeated.
#
#   HOSTFILE=hosts.txt ./scripts/cluster_campaign.sh              # the whole campaign
#   HOSTFILE=hosts.txt ./scripts/cluster_campaign.sh --plan       # list the steps and which are done; run nothing
#   HOSTFILE=hosts.txt ONLY=products-d10 ./scripts/cluster_campaign.sh   # only the steps whose id contains ONLY
#   tail -f logs/campaign.out                                     # follow it from another terminal
#
# Steps, in order (each id names its logs: logs/<id>.out and logs/<id>.err):
#   00-inventory                                  scripts/cluster_inventory.py: hardware, OS, addresses, software
#   01-check-p<p>                                 configs/cluster_check.toml at every world size (no download)
#   02-net-matrix                                 scripts/net_matrix.py: ping between every pair, TCP throughput
#                                                 of every link alone, of all links at once (ring) and of every node
#                                                 into one (incast) -> OUT/net/matrix.json
#   03-netbench-p<p>                              nhdp_gnn.netbench at every world size >= 2: the collectives over
#                                                 the network, 8 B to 16 MiB, with Hockney fits and the bytes on the
#                                                 wire per call -> OUT/net/netbench-p<p>.json
#   04-netreplay-p<p>                             nhdp_gnn.netreplay at every world size >= 2: the communication of
#                                                 every arm of the communication study, without computation
#                                                 -> OUT/net/replay-p<p>.json
#   05-netem-<setting>-p<p>                       only with NETEM_SETTINGS and password-less sudo on every node: the
#                                                 interface of every node slowed on purpose (tc netem), then 03 and
#                                                 04 at the largest world size; removed after each setting
#   10-<config>-d<depth>-<model>-<cut edges>-<partition>-p<p>-s<seed>
#                                                 one distributed run: nhdp_gnn.distributed with one process per
#                                                 worker node (torchrun, gloo), result in OUT/<key>-ddp<p>.json; the
#                                                 one-rank run of a model is made once (no partition, no cut edges)
#   99-outputs                                    OUTPUTS/minimal.zip (records, inventory, step list, scaling
#                                                 tables) and OUTPUTS/full.zip (also every log), see
#                                                 scripts/campaign_outputs.py; `python scripts/campaign_outputs.py
#                                                 ingest OUTPUTS/minimal.zip` turns them into tables under results/
#
# A step that fails (non-zero exit, no result file, or STEP_TIMEOUT) is recorded in logs/steps.tsv with its exit
# status and the campaign goes on with the next step; the next invocation tries it again. Nothing is filled in for a
# failed step: the outputs list it as failed.
#
# Environment (default in brackets):
#   HOSTFILE      worker hosts, one per line, in rank order (as for scripts/launch_cluster.sh); required for ssh
#   LAUNCHER      ssh | local [ssh]. local runs every rank on this machine (torchrun --standalone): a rehearsal
#   ENV_ACTIVATE  activate script of the Python environment on every node [/opt/cluster-env/bin/activate]
#   REPO          the repository copy on every node [$PWD]
#   PORT          first rendezvous port; step k uses PORT + k mod 1000 [29500]
#   GLOO_SOCKET_IFNAME  network interface for gloo, e.g. eno1 [unset: gloo picks one]
#   CONFIGS       base configuration of each graph [configs/hpc_products.toml configs/hpc_proteins.toml]
#   DEPTHS        [10 30]
#   WORLD_SIZES   [1 2 4 8 14]; a size larger than the host list is skipped (and listed as skipped)
#   PARTITIONS    [metis community]; explicit, so that no run falls back silently (`auto` is BFS without pymetis)
#   ARMS          model:cut_edges pairs [nhdp:drop gcn:drop gcn:halo gcnii:drop gcnii:halo]
#   SEEDS         [0 1 2]
#   EPOCHS, EVAL_EVERY  [200, 10]; fewer epochs measure time per epoch and bytes, not accuracy
#   THREADS       torch threads per rank [6, the article's 6-thread workers]
#   EXTRA         more `--field value` pairs for every run, e.g. "--hidden 64 --heads 4" [""]
#   STEP_TIMEOUT  minutes per step, 0 for none [0]
#   CHECK         run the inventory and the cluster check [yes]
#   NET           run the network steps 02-04 [yes]; they need GLOO_SOCKET_IFNAME for the counters of the right
#                 interface (else the interface that reaches rank 0 is used) and iperf3 on every node for 02
#   NET_TRAFFIC   the traffic of the communication study that 04 replays [results/net_traffic/traffic.json]
#   NETBENCH_ARGS, REPLAY_ARGS  more arguments for nhdp_gnn.netbench and nhdp_gnn.netreplay, e.g.
#                 NETBENCH_ARGS="--max-bytes 4194304" REPLAY_ARGS="--datasets cora pubmed" [""]
#   NETEM_SETTINGS  netem settings for step 05, separated by ';', e.g. "delay 200us;rate 100mbit" [""; step 05 off].
#                 Each is applied with `sudo -n tc qdisc replace dev $GLOO_SOCKET_IFNAME root netem <setting>` on
#                 every node and removed afterwards; every node also removes it by itself after NETEM_GUARD
#                 seconds [1800], so that a lost launcher cannot leave a node slowed. Without password-less sudo
#                 on every node the setting is recorded as skipped.
#   OUT, LOGS, OUTPUTS  [runs/campaign, logs, outputs]
#   PYTHON        the Python of the launcher [python3]
set -uo pipefail

LAUNCHER=${LAUNCHER:-ssh}
ENV_ACTIVATE=${ENV_ACTIVATE:-/opt/cluster-env/bin/activate}
REPO=${REPO:-$(pwd)}
PORT=${PORT:-29500}
CONFIGS=${CONFIGS:-"configs/hpc_products.toml configs/hpc_proteins.toml"}
DEPTHS=${DEPTHS:-"10 30"}
WORLD_SIZES=${WORLD_SIZES:-"1 2 4 8 14"}
PARTITIONS=${PARTITIONS:-"metis community"}
ARMS=${ARMS:-"nhdp:drop gcn:drop gcn:halo gcnii:drop gcnii:halo"}
SEEDS=${SEEDS:-"0 1 2"}
EPOCHS=${EPOCHS:-200}
EVAL_EVERY=${EVAL_EVERY:-10}
THREADS=${THREADS:-6}
EXTRA=${EXTRA:-""}
STEP_TIMEOUT=${STEP_TIMEOUT:-0}
CHECK=${CHECK:-yes}
NET=${NET:-yes}
NET_TRAFFIC=${NET_TRAFFIC:-results/net_traffic/traffic.json}
NETBENCH_ARGS=${NETBENCH_ARGS:-""}
REPLAY_ARGS=${REPLAY_ARGS:-""}
NETEM_SETTINGS=${NETEM_SETTINGS:-""}
NETEM_GUARD=${NETEM_GUARD:-1800}
OUT=${OUT:-runs/campaign}
LOGS=${LOGS:-logs}
OUTPUTS=${OUTPUTS:-outputs}
PYTHON=${PYTHON:-python3}
ONLY=${ONLY:-""}
PLAN=no
[[ "${1:-}" == "--plan" ]] && PLAN=yes

mkdir -p "$LOGS" "$OUT" "$OUTPUTS"
STEPS_TSV="$LOGS/steps.tsv"
[[ -f "$STEPS_TSV" ]] || printf 'time\tid\tstatus\texit\tseconds\tresult\n' > "$STEPS_TSV"
if [[ "$PLAN" == no ]]; then
  # everything this script prints also goes to logs/campaign.out and logs/campaign.err
  exec > >(tee -a "$LOGS/campaign.out") 2> >(tee -a "$LOGS/campaign.err" >&2)
fi

say() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"; }
record() { printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$1" "$2" "$3" "$4" "$5" >> "$STEPS_TSV"; }

HOSTS=()
if [[ "$LAUNCHER" == ssh ]]; then
  HOSTFILE=${HOSTFILE:?set HOSTFILE to a file with one worker host per line (or LAUNCHER=local for a rehearsal)}
  [[ -r "$HOSTFILE" ]] || { echo "cannot read HOSTFILE=$HOSTFILE" >&2; exit 2; }
  mapfile -t HOSTS < <(sed -e 's/\r$//' -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' "$HOSTFILE" | grep -v -e '^$' -e '^#' || true)
  (( ${#HOSTS[@]} > 0 )) || { echo "no hosts listed in $HOSTFILE" >&2; exit 2; }
  MAX_WORLD=${#HOSTS[@]}
elif [[ "$LAUNCHER" == local ]]; then
  MAX_WORLD=$(nproc)
else
  echo "LAUNCHER must be ssh or local, not '$LAUNCHER'" >&2; exit 2
fi
NIC_EXPORT=""
[[ -n "${GLOO_SOCKET_IFNAME:-}" ]] && NIC_EXPORT="export GLOO_SOCKET_IFNAME='$GLOO_SOCKET_IFNAME' && "

# The result file a run will write: <key>-ddp<world>.json, the key of its configuration with num_parts = world and
# the auxiliary loss off, as nhdp_gnn.distributed computes it.
result_name() {
  local world=$1; shift
  "$PYTHON" -c '
import sys
from dataclasses import replace
from nhdp_gnn.config import parse_args
world = int(sys.argv[1])
cfg = replace(parse_args(sys.argv[2:]), num_parts=world, aux_weight=0.0)
print(f"{cfg.key()}-ddp{world}.json")' "$world" "$@"
}

cleanup_ranks() {        # after a failure or a timeout: no rank of the step may stay behind
  if [[ "$LAUNCHER" == ssh ]]; then
    for h in "${HOSTS[@]}"; do ssh -o BatchMode=yes "$h" "pkill -f 'nhdp_gnn.distributed' || true" < /dev/null; done
  else
    pkill -f 'nhdp_gnn.distributed' || true
  fi
}

STEP_INDEX=0
# run_step ID WORLD ARGS...: one distributed run of WORLD ranks, skipped when its result exists
run_step() {
  local id=$1 world=$2; shift 2
  STEP_INDEX=$((STEP_INDEX + 1))
  [[ -n "$ONLY" && "$id" != *"$ONLY"* ]] && return 0
  if (( world > MAX_WORLD )); then
    [[ "$PLAN" == yes ]] && echo "skip     $id (only $MAX_WORLD hosts)" && return 0
    say "skip $id: world size $world, only $MAX_WORLD hosts"; record "$id" skipped - 0 -; return 0
  fi
  local name out_dir
  name=$(result_name "$world" "$@") || { say "FAILED $id: its configuration does not parse"; record "$id" failed config 0 -; return 0; }
  out_dir=$("$PYTHON" -c 'import sys; from nhdp_gnn.config import parse_args; print(parse_args(sys.argv[1:]).out_dir)' "$@")
  if [[ -f "$out_dir/$name" ]]; then
    [[ "$PLAN" == yes ]] && echo "done     $id -> $out_dir/$name" && return 0
    say "done already: $id ($out_dir/$name)"; return 0
  fi
  [[ "$PLAN" == yes ]] && echo "to run   $id ($world ranks)" && return 0

  local port=$((PORT + STEP_INDEX % 1000)) start=$SECONDS status=0
  local tmo=()
  (( STEP_TIMEOUT > 0 )) && tmo=(timeout --kill-after=60 "${STEP_TIMEOUT}m")
  say "start $id ($world ranks)"
  : > "$LOGS/$id.out"; : > "$LOGS/$id.err"
  if [[ "$LAUNCHER" == local ]]; then
    "${tmo[@]}" "$PYTHON" -m torch.distributed.run --standalone --nnodes 1 --nproc-per-node "$world" \
      -m nhdp_gnn.distributed "$@" >> "$LOGS/$id.out" 2>> "$LOGS/$id.err" || status=$?
  else
    local pids=() i quoted
    quoted=$(printf '%q ' "$@")
    for (( i = 0; i < world; i++ )); do
      "${tmo[@]}" ssh -o BatchMode=yes "${HOSTS[$i]}" "source '$ENV_ACTIVATE' && ${NIC_EXPORT}cd '$REPO' && \
        torchrun --nnodes $world --nproc-per-node 1 --node-rank $i --master-addr ${HOSTS[0]} --master-port $port \
                 -m nhdp_gnn.distributed $quoted" \
        > >(sed -u "s/^/[rank $i] /" >> "$LOGS/$id.out") 2> >(sed -u "s/^/[rank $i] /" >> "$LOGS/$id.err") < /dev/null &
      pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid" || status=$?; done
  fi
  local took=$((SECONDS - start))
  if (( status == 0 )) && [[ -f "$out_dir/$name" ]]; then
    say "ok $id in ${took}s -> $out_dir/$name"; record "$id" ok 0 "$took" "$name"
  else
    (( status == 0 )) && status=missing
    say "FAILED $id after ${took}s (exit $status); see $LOGS/$id.err"; record "$id" failed "$status" "$took" -
    cleanup_ranks
  fi
}

if [[ " $PARTITIONS " == *" metis "* ]] && ! "$PYTHON" -c "import pymetis" 2> /dev/null; then
  say "warning: PARTITIONS has metis but pymetis is not installed here; the METIS steps will fail (pip install pymetis" \
      "on every node, or leave metis out)"
fi
if [[ "$PLAN" == no ]]; then
  say "campaign: launcher $LAUNCHER, $MAX_WORLD hosts, configs: $CONFIGS; depths $DEPTHS; world sizes $WORLD_SIZES;" \
      "partitions $PARTITIONS; arms $ARMS; seeds $SEEDS; $EPOCHS epochs; code $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
fi

# --- 00: what the machines are --------------------------------------------------------------------------------
if [[ "$CHECK" == yes && ( -z "$ONLY" || "00-inventory" == *"$ONLY"* ) ]]; then
  if [[ -f "$LOGS/inventory.json" ]]; then
    [[ "$PLAN" == yes ]] && echo "done     00-inventory -> $LOGS/inventory.json" || say "done already: 00-inventory"
  elif [[ "$PLAN" == yes ]]; then
    echo "to run   00-inventory"
  else
    say "start 00-inventory"
    inv=(--out "$LOGS/inventory" --addresses subnet)
    if [[ "$LAUNCHER" == ssh ]]; then inv+=(--hosts "$HOSTFILE" --master-local --repo "$REPO"); else inv+=(--local); fi
    if "$PYTHON" scripts/cluster_inventory.py "${inv[@]}" > "$LOGS/00-inventory.out" 2> "$LOGS/00-inventory.err"; then
      say "ok 00-inventory"; record 00-inventory ok 0 0 inventory.json
    else
      say "FAILED 00-inventory (an unreachable host?); see $LOGS/00-inventory.err"; record 00-inventory failed $? 0 -
    fi
  fi
fi

# --- 01: the distributed path across the network, on a planted graph ------------------------------------------
if [[ "$CHECK" == yes ]]; then
  for p in $WORLD_SIZES; do
    run_step "01-check-p$p" "$p" --config configs/cluster_check.toml --threads "$THREADS" \
      --out_dir "$OUT/cluster-check" --cache_dir "$OUT/cluster-check/cache"
  done
fi

# --- 02-05: the network on its own (docs/NETWORK.md) -------------------------------------------------------------
NET_OUT="$OUT/net"
# run_on_ranks ID WORLD OUTFILE MODULE ARGS...: one process per host running `python -m MODULE ARGS`, under torchrun,
# skipped when OUTFILE exists; ARGS may contain @WORLD@, replaced by the world size
run_on_ranks() {
  local id=$1 world=$2 outfile=$3 module=$4; shift 4
  STEP_INDEX=$((STEP_INDEX + 1))
  [[ -n "$ONLY" && "$id" != *"$ONLY"* ]] && return 0
  if (( world > MAX_WORLD )); then
    [[ "$PLAN" == yes ]] && echo "skip     $id (only $MAX_WORLD hosts)" && return 0
    say "skip $id: world size $world, only $MAX_WORLD hosts"; record "$id" skipped - 0 -; return 0
  fi
  if [[ -f "$outfile" ]]; then
    [[ "$PLAN" == yes ]] && echo "done     $id -> $outfile" && return 0
    say "done already: $id ($outfile)"; return 0
  fi
  [[ "$PLAN" == yes ]] && echo "to run   $id ($world ranks)" && return 0
  local port=$((PORT + STEP_INDEX % 1000)) start=$SECONDS status=0 args=()
  local a; for a in "$@"; do args+=("${a//@WORLD@/$world}"); done
  local tmo=()
  (( STEP_TIMEOUT > 0 )) && tmo=(timeout --kill-after=60 "${STEP_TIMEOUT}m")
  say "start $id ($world ranks)"
  : > "$LOGS/$id.out"; : > "$LOGS/$id.err"
  mkdir -p "$(dirname "$outfile")"
  if [[ "$LAUNCHER" == local ]]; then
    "${tmo[@]}" "$PYTHON" -m torch.distributed.run --standalone --nnodes 1 --nproc-per-node "$world" \
      -m "$module" "${args[@]}" >> "$LOGS/$id.out" 2>> "$LOGS/$id.err" || status=$?
  else
    local pids=() i quoted
    quoted=$(printf '%q ' "${args[@]}")
    for (( i = 0; i < world; i++ )); do
      "${tmo[@]}" ssh -o BatchMode=yes "${HOSTS[$i]}" "source '$ENV_ACTIVATE' && ${NIC_EXPORT}cd '$REPO' && \
        torchrun --nnodes $world --nproc-per-node 1 --node-rank $i --master-addr ${HOSTS[0]} --master-port $port \
                 -m $module $quoted" \
        > >(sed -u "s/^/[rank $i] /" >> "$LOGS/$id.out") 2> >(sed -u "s/^/[rank $i] /" >> "$LOGS/$id.err") < /dev/null &
      pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid" || status=$?; done
  fi
  local took=$((SECONDS - start))
  if (( status == 0 )) && [[ -f "$outfile" ]]; then
    say "ok $id in ${took}s -> $outfile"; record "$id" ok 0 "$took" "$(basename "$outfile")"
  else
    (( status == 0 )) && status=missing
    say "FAILED $id after ${took}s (exit $status); see $LOGS/$id.err"; record "$id" failed "$status" "$took" -
    if [[ "$LAUNCHER" == ssh ]]; then
      for h in "${HOSTS[@]}"; do ssh -o BatchMode=yes "$h" "pkill -f '$module' || true" < /dev/null; done
    else
      pkill -f "$module" || true
    fi
  fi
}

net_round() {      # net_round SUFFIX WORLDS: netbench and replay at the given world sizes
  local suffix=$1 worlds=$2 p
  for p in $worlds; do
    (( p < 2 )) && continue
    # shellcheck disable=SC2086  # NETBENCH_ARGS holds several words on purpose
    run_on_ranks "03-netbench${suffix}-p$p" "$p" "$NET_OUT/netbench${suffix}-p$p.json" nhdp_gnn.netbench \
      --out "$NET_OUT/netbench${suffix}-p$p.json" --label "cluster${suffix}" $NETBENCH_ARGS
  done
  for p in $worlds; do
    (( p < 2 )) && continue
    # shellcheck disable=SC2086  # REPLAY_ARGS holds several words on purpose
    run_on_ranks "04-netreplay${suffix}-p$p" "$p" "$NET_OUT/replay${suffix}-p$p.json" nhdp_gnn.netreplay \
      --plan-from "$NET_TRAFFIC" --out "$NET_OUT/replay${suffix}-p$p.json" --label "cluster${suffix}" $REPLAY_ARGS
  done
}

if [[ "$NET" == yes ]]; then
  if [[ -z "$ONLY" || "02-net-matrix" == *"$ONLY"* ]]; then
    if [[ "$LAUNCHER" != ssh ]]; then
      [[ "$PLAN" == yes ]] && echo "skip     02-net-matrix (needs LAUNCHER=ssh)" || { say "skip 02-net-matrix: needs LAUNCHER=ssh"; record 02-net-matrix skipped - 0 -; }
    elif [[ -f "$NET_OUT/matrix.json" ]]; then
      [[ "$PLAN" == yes ]] && echo "done     02-net-matrix -> $NET_OUT/matrix.json" || say "done already: 02-net-matrix"
    elif [[ "$PLAN" == yes ]]; then
      echo "to run   02-net-matrix"
    else
      say "start 02-net-matrix"; mkdir -p "$NET_OUT"; t0=$SECONDS
      if "$PYTHON" scripts/net_matrix.py --hosts "$HOSTFILE" --out "$NET_OUT/matrix.json" --label cluster \
           > "$LOGS/02-net-matrix.out" 2> "$LOGS/02-net-matrix.err"; then
        say "ok 02-net-matrix"; record 02-net-matrix ok 0 $((SECONDS - t0)) matrix.json
      else
        say "FAILED 02-net-matrix; see $LOGS/02-net-matrix.err"; record 02-net-matrix failed $? $((SECONDS - t0)) -
      fi
    fi
  fi
  net_round "" "$WORLD_SIZES"
fi

if [[ -n "$NETEM_SETTINGS" ]]; then
  BIG=0; for p in $WORLD_SIZES; do (( p > BIG && p <= MAX_WORLD )) && BIG=$p; done
  IFS=';' read -r -a NETEM_LIST <<< "$NETEM_SETTINGS"
  for setting in "${NETEM_LIST[@]}"; do
    setting=$(echo "$setting" | sed -e 's/^ *//' -e 's/ *$//'); [[ -z "$setting" ]] && continue
    tag="-netem-$(echo "$setting" | tr -c 'A-Za-z0-9' '_' | sed -e 's/_*$//')"
    if [[ "$LAUNCHER" != ssh || -z "${GLOO_SOCKET_IFNAME:-}" ]]; then
      say "skip 05$tag: needs LAUNCHER=ssh and GLOO_SOCKET_IFNAME"; record "05$tag" skipped - 0 -; continue
    fi
    if [[ -f "$NET_OUT/netbench$tag-p$BIG.json" && -f "$NET_OUT/replay$tag-p$BIG.json" ]]; then
      say "done already: 05$tag"; continue
    fi
    [[ "$PLAN" == yes ]] && { echo "to run   05$tag (netem '$setting' on every node, then 03/04 at p=$BIG)"; continue; }
    ok=yes
    for (( i = 0; i < BIG; i++ )); do
      ssh -o BatchMode=yes "${HOSTS[$i]}" "sudo -n true" < /dev/null 2>/dev/null || { ok=no; break; }
    done
    if [[ "$ok" != yes ]]; then
      say "skip 05$tag: password-less sudo is missing on ${HOSTS[$i]}"; record "05$tag" skipped no-sudo 0 -; continue
    fi
    say "start 05$tag: netem '$setting' on $GLOO_SOCKET_IFNAME of $BIG nodes (removed by every node after ${NETEM_GUARD}s)"
    for (( i = 0; i < BIG; i++ )); do
      ssh -o BatchMode=yes "${HOSTS[$i]}" "sudo -n tc qdisc replace dev '$GLOO_SOCKET_IFNAME' root netem $setting && \
        (sudo -n sh -c 'sleep $NETEM_GUARD; tc qdisc del dev $GLOO_SOCKET_IFNAME root' > /dev/null 2>&1 &)" < /dev/null \
        || ok=no
    done
    if [[ "$ok" == yes ]]; then
      net_round "$tag" "$BIG"
    else
      say "FAILED 05$tag: netem could not be set on every node"; record "05$tag" failed tc 0 -
    fi
    for (( i = 0; i < BIG; i++ )); do
      ssh -o BatchMode=yes "${HOSTS[$i]}" "sudo -n tc qdisc del dev '$GLOO_SOCKET_IFNAME' root" < /dev/null 2>/dev/null || true
    done
    say "removed netem from $BIG nodes"
  done
fi

# --- 10: the scaling runs -----------------------------------------------------------------------------------------
# One rank has no partition and no cut edges: its run is made once per model, depth and seed (with the first
# partition and cut_edges = drop) and is the T1 of every arm of that model.
FIRST_PART=${PARTITIONS%% *}
declare -A SEEN=()
for cfg in $CONFIGS; do
  stem=$(basename "$cfg" .toml); stem=${stem#hpc_}
  for depth in $DEPTHS; do
    for arm in $ARMS; do
      model=${arm%%:*}
      for part in $PARTITIONS; do
        for p in $WORLD_SIZES; do
          cut=${arm#*:}; prt=$part
          (( p == 1 )) && { cut=drop; prt=$FIRST_PART; }
          for seed in $SEEDS; do
            id="10-$stem-d$depth-$model-$cut-$prt-p$p-s$seed"
            [[ -n "${SEEN[$id]:-}" ]] && continue
            SEEN[$id]=1
            # shellcheck disable=SC2086  # EXTRA holds several words on purpose
            run_step "$id" "$p" --config "$cfg" --depth "$depth" --model "$model" --cut_edges "$cut" \
              --partition "$prt" --seed "$seed" --epochs "$EPOCHS" --patience "$EPOCHS" --eval_every "$EVAL_EVERY" \
              --threads "$THREADS" --out_dir "$OUT" $EXTRA
          done
        done
      done
    done
  done
done

# --- 99: the two zip files ------------------------------------------------------------------------------------
if [[ "$PLAN" == yes ]]; then
  echo "then     99-outputs -> $OUTPUTS/minimal.zip, $OUTPUTS/full.zip"
  exit 0
fi
say "start 99-outputs"
if "$PYTHON" scripts/campaign_outputs.py pack --runs "$OUT" --logs "$LOGS" --out "$OUTPUTS" \
     --configs $CONFIGS configs/cluster_check.toml > "$LOGS/99-outputs.out" 2> "$LOGS/99-outputs.err"; then
  cat "$LOGS/99-outputs.out"
  say "ok 99-outputs"
else
  say "FAILED 99-outputs; see $LOGS/99-outputs.err"; exit 1
fi
failed=$(awk -F'\t' 'NR > 1 { last[$2] = $3 } END { n = 0; for (k in last) if (last[k] == "failed") n++; print n }' "$STEPS_TSV")
say "campaign finished: $failed step(s) failed at their last attempt ($STEPS_TSV); run this script again to retry them"
(( failed == 0 ))
