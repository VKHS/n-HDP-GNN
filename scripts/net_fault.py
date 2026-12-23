"""Inject one fault into a distributed job that is at work on the emulated star, and record how the ranks end.

    sudo python scripts/net_fault.py --world 4 --fault kill --victim 3 --out runs/net/smoke/killed-rank.json \\
        -- python -m nhdp_gnn.distributed --dataset cora --num_parts 4 --epochs 1000000 --patience 1000000

The job runs one rank per node under ``scripts/emulate_star.py run``. The fault strikes node ``--victim`` only once the
job is demonstrably at work: when the victim's link has carried ``--after-mb`` megabytes since the start and still
carries traffic during the second before the fault. A job that ends or never gets there within ``--start-limit``
seconds is not struck, and the record says so (``struck: false``): its ranks' errors are then no evidence about the
fault. The faults:

- ``kill``: every process in the victim's network namespace is killed (SIGKILL), as when a machine crashes or its run
  is killed: the kernel closes its connections and the peers learn it at once;
- ``link-down``: the switch's end of the victim's cable goes down, as when a cable is pulled or a port fails: nothing
  is closed, the packets are lost, and the peers learn it only when their own time limit runs out
  (``--net_timeout_min`` of nhdp_gnn.distributed, ``--timeout-min`` of nhdp_gnn.netbench) or, with data under way,
  when TCP has sent it 15 times again in vain, after about 15 minutes. The cable is plugged in again at the end, and
  the record says after how many seconds the victim answered a ping again.

The record holds the traffic before the fault, every rank's exit code and the seconds from the fault until it had
stopped, and the last error each rank wrote with its kind: ``time limit`` (gloo's), ``TCP gave up``, ``connection
closed``, ``other``, or ``none`` when it wrote none, as a killed rank does. Needs root, like the emulator.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from emulate_star import address, in_ns, ns, outer  # noqa: E402

KINDS = (("TCP gave up", r"no route to host|connection timed out|unreachable"),
         ("time limit", r"timed out|time-?out"),
         ("connection closed", r"closed by peer|reset by peer|broken pipe|connection refused|socket closed|"
                               r"(?:read|write) error"))


def error_of(path: Path) -> dict:
    """The last error line of a rank's log and its kind."""
    try:
        lines = [x.strip() for x in path.read_text(errors="replace").splitlines() if x.strip()]
    except OSError:
        return {"kind": "no log", "line": ""}
    hits = [x for x in lines if re.search(r"\w*(?:Error|Exception|Interrupt)\b\s*:", x)]
    if not hits:
        return {"kind": "none", "line": ""}
    kind = next((k for k, pattern in KINDS if re.search(pattern, hits[-1], flags=re.I)), "other")
    return {"kind": kind, "line": hits[-1][:240]}


def link_bytes(node: int) -> int:
    """Bytes through the switch's end of the node's cable since the star was built, both directions."""
    base = f"/sys/class/net/{outer(node)}/statistics"
    out = subprocess.run(in_ns(None, ["cat", f"{base}/rx_bytes", f"{base}/tx_bytes"]), capture_output=True, text=True)
    return sum(int(x) for x in out.stdout.split())


def answers(src: int, dst: int, seconds: float) -> float | None:
    """Seconds until node ``src`` gets an answer to a ping of node ``dst``, or None after ``seconds``."""
    t0 = time.time()
    while time.time() - t0 < seconds:
        if subprocess.run(in_ns(src, ["ping", "-c", "1", "-W", "1", address(dst)]), capture_output=True).returncode == 0:
            return round(time.time() - t0, 2)
        time.sleep(0.1)
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", default="runs/net/emulated/star.json", help="the emulated star's state file")
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--fault", choices=["kill", "link-down"], required=True)
    ap.add_argument("--victim", type=int, required=True, help="node (rank) that the fault strikes")
    ap.add_argument("--after-mb", type=float, default=10.0,
                    help="megabytes the victim's link must have carried before the fault [10]")
    ap.add_argument("--start-limit", type=float, default=180.0, help="seconds to wait for that [180]")
    ap.add_argument("--limit", type=float, default=300.0,
                    help="seconds after the fault at which the launcher kills every rank that is left [300]")
    ap.add_argument("--ranks-dir", default=None, help="where the ranks' logs go [next to --out]")
    ap.add_argument("--user", default="", help="run the ranks as this user, not as root")
    ap.add_argument("--out", required=True)
    ap.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    cmd = a.command[1:] if a.command and a.command[0] == "--" else a.command
    if not cmd:
        sys.exit("give the job's command after --")
    out = Path(a.out)
    ranks_dir = Path(a.ranks_dir) if a.ranks_dir else out.with_suffix("")
    star = [sys.executable, str(HERE / "emulate_star.py"), "--state", a.state]
    base, t0 = link_bytes(a.victim), time.time()
    job = subprocess.Popen([*star, "run", "--world", str(a.world), "--out-dir", str(ranks_dir), "--user", a.user,
                            "--timeout", str(a.start_limit + a.limit), "--", *cmd])
    while job.poll() is None and time.time() - t0 < a.start_limit and link_bytes(a.victim) - base < a.after_mb * 1e6:
        time.sleep(0.1)
    b1, t1 = link_bytes(a.victim), time.time()
    time.sleep(1.0)
    b2, t2 = link_bytes(a.victim), time.time()
    rate = (b2 - b1) / (t2 - t1)
    struck = job.poll() is None and b2 - base >= a.after_mb * 1e6 and rate > 0
    what, back = "not struck: the job was not at work", None
    if struck and a.fault == "kill":
        pids = subprocess.run(["ip", "netns", "pids", ns(a.victim)], capture_output=True, text=True).stdout.split()
        subprocess.run(["kill", "-9", *pids], capture_output=True)
        what = f"killed {len(pids)} process(es) of node {a.victim}"
    elif struck:
        subprocess.run([*star, "link", "--node", str(a.victim), "--down"], capture_output=True, text=True, check=True)
        what = f"link of node {a.victim} down"
    t_fault = time.time()
    if struck:
        try:
            job.wait(timeout=a.limit)
        except subprocess.TimeoutExpired:
            pass
    if job.poll() is None:
        job.terminate()                          # the launcher takes its ranks down with it
        job.wait(timeout=30)
    if struck and a.fault == "link-down":
        subprocess.run([*star, "link", "--node", str(a.victim), "--up"], capture_output=True, text=True, check=True)
        back = answers(0 if a.victim else 1, a.victim, 15)
    log = ranks_dir / "qdisc.json"
    run = json.loads(log.read_text()) if log.exists() else {}
    ended = [None if e is None else round(run["started_unix"] + e - t_fault, 2) for e in run.get("ended_s", [])]
    record = {"tool": "scripts/net_fault.py", "fault": a.fault, "victim": a.victim, "world": a.world, "struck": struck,
              "action": what, "seconds_until_fault": round(t_fault - t0, 2) if struck else None,
              "victim_link_mb_before_fault": round((b2 - base) / 1e6, 2),
              "victim_link_mb_per_s_at_fault": round(rate / 1e6, 3), "command": [Path(cmd[0]).name, *cmd[1:]],
              "exit_codes": run.get("exit_codes"), "stopped_after_fault_s": ended if struck else None,
              "errors": {str(r): error_of(ranks_dir / f"rank{r}.err") for r in range(a.world)},
              "limit_s": a.limit, "answers_again_after_s": back}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1) + "\n")
    print(f"{what}; exit codes {record['exit_codes']}, stopped after {record['stopped_after_fault_s']} s")
    return 0 if struck else 1


if __name__ == "__main__":
    sys.exit(main())
