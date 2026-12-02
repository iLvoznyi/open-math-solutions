"""One-command master verification script for OEIS A160324 (m = 3) release repository.

Usage:
  py -3 verify_all.py            # Fast full suite (~60-90s): exact_poly + T01..T10 + GRH cert sanity
  py -3 verify_all.py --full     # Also re-runs full 15,306-leaf GRH analytic auditor & C# prefix auditor
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

REL = pathlib.Path(__file__).resolve().parent
OBS = REL / "obstructions_and_forms"
GRH = REL / "grh_tail"
PREF = REL / "prefix_verifier"


def run_step(label: str, cmd: list[str], cwd: pathlib.Path, timeout: int = 180) -> tuple[bool, float, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(OBS), env.get("PYTHONPATH", "")])
    env["PYTHONUTF8"] = "1"
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    dt = time.perf_counter() - t0
    ok = proc.returncode == 0
    tail = (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()
    if len(tail) > 500:
        tail = tail[-500:]
    return ok, dt, tail


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="Also run full GRH analytic auditor & C# prefix auditor")
    args = ap.parse_args()

    py = sys.executable
    steps: list[tuple[str, list[str], pathlib.Path, int]] = [
        ("exact_poly self-test", [py, str(OBS / "exact_poly.py")], OBS, 30),
        ("paper consistency & math check", [py, str(REL / "paper" / "check_final_paper.py")], REL / "paper", 60),
    ]
    for i in range(1, 11):
        tid = f"T{i:02d}"
        steps.append((f"verify_{tid}", [py, str(OBS / f"verify_{tid}.py")], OBS, 120))

    # Validate GRH JSON certificate integrity
    cert_path = GRH / "data" / "r2_final_grh_certificate.json"
    cert = json.loads(cert_path.read_text(encoding="utf-8"))
    print(f"[INFO] Loaded GRH certificate: {cert_path.name} (keys={list(cert.keys())[:6]}...)")

    if args.full:
        steps.append(("GRH analytic full audit (15,306 leaves)", [py, str(GRH / "audit_r2_analytic.py")], GRH, 600))
        if os.name == "nt":
            steps.append(("C# prefix verifier audit", [py, str(PREF / "audit_prefix_verifier.py")], PREF, 300))

    all_ok = True
    total_t = 0.0
    print("=" * 78)
    for label, cmd, cwd, timeout in steps:
        ok, dt, tail = run_step(label, cmd, cwd, timeout=timeout)
        total_t += dt
        status = "PASS" if ok else "FAIL"
        print(f"[{status:4s}] {label:42s} ({dt:6.2f}s)")
        if not ok:
            all_ok = False
            print("  --- FAILURE TAIL ---")
            print(tail)
    print("=" * 78)
    print(f"OVERALL: {'ALL PASSED' if all_ok else 'FAILURES DETECTED'} in {total_t:.2f}s")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
