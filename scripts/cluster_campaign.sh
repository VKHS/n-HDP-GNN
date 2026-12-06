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
