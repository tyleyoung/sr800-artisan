#!/usr/bin/env python3
"""Print the open_loop vs track proof table (and robustness checks)."""

from __future__ import annotations

import json
from plant import compare_fan_bump, simulate


def main() -> None:
    rows = {}
    for name in ("open_loop", "pid_heat", "airpath", "track"):
        m = simulate(controller=name).metrics
        rows[name] = {
            "rmse_bt": round(m["rmse_bt"], 2),
            "rmse_ror": round(m["rmse_ror"], 2),
            "drop_bt": round(m["drop_bt"], 1),
            "target_drop_bt": round(m["target_drop_bt"], 1),
        }

    ol = rows["open_loop"]
    tr = rows["track"]
    print("Nominal (start at turning point)")
    print(f"  {'controller':12} {'BT_RMSE':>8} {'RoR_RMSE':>8} {'drop':>10}")
    for name, r in rows.items():
        print(f"  {name:12} {r['rmse_bt']:8.2f} {r['rmse_ror']:8.2f} {r['drop_bt']:5.1f}/{r['target_drop_bt']:.1f}")
    print(
        f"\n  track vs open_loop: BT {(ol['rmse_bt']-tr['rmse_bt'])/ol['rmse_bt']*100:+.1f}%  "
        f"RoR {(ol['rmse_ror']-tr['rmse_ror'])/ol['rmse_ror']*100:+.1f}%"
    )

    print("\nFan +5% bump @ t=240s (mean ΔRoR over 60s)")
    bump = compare_fan_bump(240.0, 5.0)
    for name, r in bump.items():
        if "mean_delta_ror" in r:
            print(f"  {name:12} ΔRoR={r['mean_delta_ror']:+.3f}  max|Δ|={r['max_abs_delta_ror']:.3f}")

    print(json.dumps({"nominal": rows, "fan_bump": {
        k: {kk: vv for kk, vv in v.items() if kk != "metrics_base" and kk != "metrics_bump"}
        for k, v in bump.items()
    }}, indent=2))


if __name__ == "__main__":
    main()
