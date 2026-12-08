#!/usr/bin/env python3
"""CLI for the SR800 roast simulator.

Examples:
  python run_sim.py --controller airpath
  python run_sim.py --controller open_loop --fan-bump-at 300 --fan-bump 5
  python run_sim.py --compare-bump
  python run_sim.py --controller airpath --csv /tmp/sim.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from plant import BT_WEIRD, CONTROLLERS, compare_fan_bump, compare_weird_bt, simulate


def main() -> None:
    ap = argparse.ArgumentParser(description="SR800 roast plant simulator")
    ap.add_argument("--controller", choices=sorted(CONTROLLERS), default="track")
    ap.add_argument("--duration", type=float, default=None, help="seconds (default: median roast)")
    ap.add_argument("--charge-bt", type=float, default=None)
    ap.add_argument("--dt", type=float, default=1.0)
    ap.add_argument("--fan-bump-at", type=float, default=None, help="time (s) to bump fan")
    ap.add_argument("--fan-bump", type=float, default=5.0)
    ap.add_argument("--fan-bump-hold", type=float, default=30.0)
    ap.add_argument("--compare-bump", action="store_true", help="compare fan-bump RoR disturbance")
    ap.add_argument(
        "--weird",
        choices=sorted(BT_WEIRD),
        default="none",
        help="weird BT disturbance scenario",
    )
    ap.add_argument("--compare-weird", action="store_true", help="open_loop vs track under weird BT")
    ap.add_argument("--csv", type=Path, default=None)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    if args.compare_bump:
        report = compare_fan_bump(bump_at_s=args.fan_bump_at or 300.0, delta=args.fan_bump)
        print(json.dumps(report, indent=2))
        return

    if args.compare_weird:
        print(json.dumps(compare_weird_bt(), indent=2))
        return

    result = simulate(
        controller=args.controller,
        duration_s=args.duration,
        charge_bt=args.charge_bt,
        dt_s=args.dt,
        fan_bump_at_s=args.fan_bump_at,
        fan_bump_delta=args.fan_bump,
        fan_bump_hold_s=args.fan_bump_hold,
        weird=args.weird,
    )
    print(f"controller={args.controller}")
    for k, v in result.metrics.items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")

    if args.csv:
        with args.csv.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_s", "bt", "ror", "heat", "fan", "theta", "phi", "bt_tgt", "ror_tgt"])
            for i in range(len(result.t)):
                w.writerow([
                    f"{result.t[i]:.1f}",
                    f"{result.bt[i]:.2f}",
                    f"{result.ror[i]:.2f}",
                    f"{result.heat[i]:.2f}",
                    f"{result.fan[i]:.2f}",
                    f"{result.theta[i]:.2f}",
                    f"{result.phi[i]:.2f}",
                    f"{result.bt_tgt[i]:.2f}",
                    f"{result.ror_tgt[i]:.2f}",
                ])
        print(f"wrote {args.csv}")

    if args.json_out:
        payload = {
            "controller": args.controller,
            "metrics": result.metrics,
            "t": result.t.tolist(),
            "bt": result.bt.tolist(),
            "ror": result.ror.tolist(),
            "heat": result.heat.tolist(),
            "fan": result.fan.tolist(),
        }
        args.json_out.write_text(json.dumps(payload))
        print(f"wrote {args.json_out}")


if __name__ == "__main__":
    main()
