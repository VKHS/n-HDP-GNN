# Shared by scripts/net_smoke.sh and scripts/emulated_campaign.sh. Both build the emulated star, which needs root, and
# run on it programs that need the Python in which the user installed this repository, which root does not have. Source
# it with TITLE, REPO and SELF set. It finds out who called, and in which environment (sudo drops the environment, but
# the sudo process itself still has it), and defines:
#
#   stop LINE...           say why the script does not start, and end it with status 2
#   caller_options NAME... take these variables from the calling shell when sudo dropped them (NODES=6 sudo ./scripts/...)
#   as_user COMMAND...     COMMAND as the user who called, in the environment of the calling shell
#   own DIR                DIR, with the folders above it inside the repository, belongs to that user
#   find_programs NAME...  add the missing ones to PROBLEMS, with the packages that have them
#   find_python            PYTHON, the Python that can run this repository: the one named by PYTHON, else the calling
#                          shell's python3, else .venv or venv in the repository. META says which versions it has. With
#                          none, PROBLEMS says what each one lacks
#   become_root NAME...    start the script again through sudo with PYTHON and these variables
#   tool                   the words before a program of root's own, which runs in the same Python
export LC_ALL=C                                                 # numbers with a point, messages in English
stop() { printf '%s did not start.\n' "$TITLE" >&2; printf '  %s\n' "$@" >&2; exit 2; }
[[ $(uname -s) == Linux ]] || stop "It needs Linux (network namespaces)."

PROBLEMS=()
USER_PATH=$PATH USER_PYTHONPATH=${PYTHONPATH:-} USER_ENV=()
export PATH="$PATH:/usr/sbin:/sbin"                             # ip, tc, ethtool
ROOT=$(( $(id -u) == 0 ))
if (( ROOT )); then RUN_AS=${SUDO_USER:-root}; id "$RUN_AS" > /dev/null 2>&1 || RUN_AS=root; else RUN_AS=$(id -un); fi
USER_HOME=$(getent passwd "$RUN_AS" | cut -d: -f6)
if (( ROOT )) && [[ $RUN_AS != root ]]; then
  p=$PPID
  while [[ ${p:-0} -gt 1 && $(cat "/proc/$p/comm" 2> /dev/null) != sudo ]]; do
    p=$(awk '/^PPid:/ {print $2}' "/proc/$p/status" 2> /dev/null)
  done
  [[ ${p:-0} -gt 1 ]] && mapfile -d '' -t USER_ENV < "/proc/$p/environ"
fi
for v in "${USER_ENV[@]}"; do
  case $v in PATH=*) USER_PATH=${v#PATH=} ;; PYTHONPATH=*) USER_PYTHONPATH=${v#PYTHONPATH=} ;; esac
done
export PYTHONPATH="$REPO${USER_PYTHONPATH:+:$USER_PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1

caller_options() {
  local v name
  for v in "${USER_ENV[@]}"; do
    for name in PYTHON "$@"; do
      [[ $v == "$name="* && ! -v $name ]] && printf -v "$name" '%s' "${v#*=}"
    done
  done
  return 0
}

as_user() {
  if (( ! ROOT )) || [[ $RUN_AS == root ]]; then "$@"; return; fi
  setpriv --reuid="$(id -u "$RUN_AS")" --regid="$(id -g "$RUN_AS")" --init-groups -- env -i "${USER_ENV[@]}" \
    HOME="$USER_HOME" USER="$RUN_AS" LOGNAME="$RUN_AS" PYTHONPATH="$PYTHONPATH" PYTHONDONTWRITEBYTECODE=1 "$@"
}

own() {
  mkdir -p "$1" && [[ $RUN_AS != root ]] || return 0
  local p=$1 owner; owner="$(id -u "$RUN_AS"):$(id -g "$RUN_AS")"
  chown -R "$owner" "$p"
  [[ $p != /* && $p != *..* ]] || return 0
  while p=$(dirname "$p") && [[ $p != . ]]; do [[ $(stat -c %u "$p") != 0 ]] || chown "$owner" "$p"; done
}

find_programs() {
  local name missing=()
  local -A package=([ip]=iproute2 [tc]=iproute2 [ss]=iproute2 [ping]=iputils-ping [setpriv]=util-linux)
  for name in "$@"; do command -v "$name" > /dev/null || missing+=("${package[$name]:-$name}"); done
  (( ${#missing[@]} == 0 )) \
    || PROBLEMS+=("Programs are missing. Ubuntu: sudo apt install $(printf '%s\n' "${missing[@]}" | sort -u | paste -sd ' ')")
}

PROBE='
import json, os, platform, subprocess, sys, time
need = []
if sys.version_info < (3, 11):
    need.append(f"Python 3.11 or later (this is {platform.python_version()})")
versions = {}
for name in ("numpy", "torch", "torch_geometric"):
    try:
        versions[name] = __import__(name).__version__
    except Exception as exc:
        need.append(f"{name} ({type(exc).__name__}: {exc})")
if not need:
    try:
        import nhdp_gnn.distributed, nhdp_gnn.netbench, nhdp_gnn.netreplay
    except Exception as exc:
        need.append(f"nhdp_gnn ({type(exc).__name__}: {exc})")
if any("torch.jit" in x for x in need):
    need.append("a PyTorch before 2.16, which this PyTorch Geometric needs: pip install \"torch<2.16\"")
if need:
    sys.exit("lacks " + "; ".join(need))
def git(*a):
    try:
        r = subprocess.run(["git", *a], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    except OSError:
        return None
dirty = git("status", "--porcelain", "--untracked-files=no")
print(json.dumps({"started": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
                  "code": git("rev-parse", "--short", "HEAD") or "unknown",
                  "code_dirty": None if dirty is None else bool(dirty), "cpus": os.cpu_count(),
                  "kernel": platform.release(), "python": platform.python_version(), "torch": versions["torch"],
                  "pyg": versions["torch_geometric"], "interpreter": sys.executable}))
'
find_python() {
  local c d found answer tried=() candidates=()
  if [[ -n ${PYTHON:-} ]]; then candidates=("$PYTHON")
  else
    found=$(PATH="$USER_PATH" type -P python3) && candidates+=("$found")
    for d in .venv venv; do [[ -x $d/bin/python ]] && candidates+=("$REPO/$d/bin/python"); done
  fi
  for c in "${candidates[@]}"; do
    if answer=$(as_user "$c" -W ignore -c "$PROBE" 2>&1); then
      META=$(tail -1 <<< "$answer")
      PYTHON=$(sed -n 's/.*"interpreter": "\([^"]*\)".*/\1/p' <<< "$META")
      META=$(sed 's/, "interpreter": "[^"]*"//' <<< "$META")    # no path of this machine in a record
      tool=(env HOME="$USER_HOME" "$PYTHON" -W ignore)
      return 0
    fi
    tried+=("  $c $(tail -1 <<< "$answer")")
  done
  PROBLEMS+=("No Python that can run this repository was found:" "${tried[@]:-  no python3 at all}"
             "Activate the environment in which you installed it (README, Install) and run it again,"
             "or name its Python: PYTHON=/path/to/.venv/bin/python ${SELF/#$REPO/.}")
  return 1
}

become_root() {
  local name words=()
  for name in PYTHON "$@"; do words+=("$name=${!name-}"); done
  command -v sudo > /dev/null || stop "It needs root, and sudo is not installed: run it as root."
  echo "The emulated network needs root; sudo may ask for your password."
  exec sudo env "${words[@]}" "$SELF"
}
