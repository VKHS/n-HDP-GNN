"""Inject one fault into a distributed job running on the emulated star, and record how the ranks end.

    sudo python scripts/net_fault.py --world 4 --fault kill --victim 3 --after 8 --out runs/net/smoke/killed-rank.json \\
        -- python -m nhdp_gnn.netbench --ops all_reduce --sizes 4194304 --budget 300 --out /tmp/never.json

The job runs one rank per node under ``scripts/emulate_star.py run``. After ``--after`` seconds the fault strikes
node ``--victim``:

- ``kill``: every process in the node's network namespace is killed (SIGKILL), as when a machine crashes or its run
  is killed: its kernel closes its connections and the peers learn it at once;
- ``link-down``: the switch's end of the node's cable goes down, as when a cable is pulled or a port fails: nothing
  is closed, the packets are lost, and the peers learn it only when their own time limit runs out (gloo's timeout,
  ``--timeout-min`` of nhdp_gnn.netbench). The link is brought up again at the end.

The record holds every rank's exit code, the seconds from the fault until the last rank had stopped, and the last
error line each rank wrote. Needs root, like the emulator.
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


def last_error(path: Path) -> str:
    try:
        lines = [x.strip() for x in path.read_text(errors="replace").splitlines() if x.strip()]
    except OSError:
        return ""
    hits = [x for x in lines if re.search(r"error|exception|timed out|closed|reset|refused", x, flags=re.I)]
    return (hits or lines or [""])[-1][:240]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", default="runs/net/emulated/star.json", help="the emulated star's state file")
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--fault", choices=["kill", "link-down"], required=True)
    ap.add_argument("--victim", type=int, required=True, help="node (rank) that the fault strikes")
    ap.add_argument("--after", type=float, default=8.0, help="seconds after the start [8]")
    ap.add_argument("--limit", type=float, default=300.0, help="seconds after which the launcher kills every rank [300]")
    ap.add_argument("--ranks-dir", default=None, help="where the ranks' logs go [next to --out]")
    ap.add_argument("--out", required=True)
    ap.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    cmd = a.command[1:] if a.command and a.command[0] == "--" else a.command
    if not cmd:
        sys.exit("give the job's command after --")
    out = Path(a.out)
    ranks_dir = Path(a.ranks_dir) if a.ranks_dir else out.with_suffix("")
    star = [sys.executable, str(HERE / "emulate_star.py"), "--state", a.state]
    t0 = time.time()
    job = subprocess.Popen([*star, "run", "--world", str(a.world), "--out-dir", str(ranks_dir),
                            "--timeout", str(a.limit), "--", *cmd])
    time.sleep(a.after)
    still = job.poll() is None
    if a.fault == "kill":
        pids = subprocess.run(["ip", "netns", "pids", f"nhdpn{a.victim}"], capture_output=True, text=True).stdout.split()
        subprocess.run(["kill", "-9", *pids], capture_output=True)
        what = f"killed {len(pids)} process(es) of node {a.victim}"
    else:
        subprocess.run([*star, "link", "--node", str(a.victim), "--down"], capture_output=True, text=True, check=True)
        what = f"link of node {a.victim} down"
    t_fault = time.time()
    try:
        job.wait(timeout=a.limit + 60)
    except subprocess.TimeoutExpired:
        job.kill()
    t_end = time.time()
    if a.fault == "link-down":
        subprocess.run([*star, "link", "--node", str(a.victim), "--up"], capture_output=True, text=True)
    run = json.loads((ranks_dir / "qdisc.json").read_text()) if (ranks_dir / "qdisc.json").exists() else {}
    record = {"tool": "scripts/net_fault.py", "fault": a.fault, "victim": a.victim, "world": a.world,
              "after_s": a.after, "job_running_at_fault": still, "action": what, "command": cmd,
              "exit_codes": run.get("exit_codes"), "seconds_after_fault": round(t_end - t_fault, 2),
              "seconds": round(t_end - t0, 2), "limit_s": a.limit,
              "errors": {str(r): last_error(ranks_dir / f"rank{r}.err") for r in range(a.world)}}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1) + "\n")
    print(f"{what}; the ranks ended {record['seconds_after_fault']} s later with exit codes {record['exit_codes']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
