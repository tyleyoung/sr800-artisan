#!/usr/bin/env python3
"""Print the open_loop vs track proof table (and robustness checks)."""

from __future__ import annotations

import json
from plant import BT_WEIRD, compare_fan_bump, compare_weird_bt, simulate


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

    print("\nWeird BT stress tests (open_loop vs track)")
    weird = compare_weird_bt()
    print(f"  {'scenario':16} {'ol BT':>7} {'tr BT':>7} {'ol peak':>8} {'tr peak':>8} {'tr maxΔH':>9}")
    for name, row in weird.items():
        ol_r = row.get("open_loop", {})
        tr_r = row.get("track", {})
        print(
            f"  {name:16} {ol_r.get('rmse_bt', 0):7.2f} {tr_r.get('rmse_bt', 0):7.2f} "
            f"{ol_r.get('peak_abs_bt_err', 0):8.1f} {tr_r.get('peak_abs_bt_err', 0):8.1f} "
            f"{tr_r.get('max_abs_dH', 0):9.1f}"
        )

    print(json.dumps({
        "nominal": rows,
        "fan_bump": {
            k: {kk: vv for kk, vv in v.items() if kk != "metrics_base" and kk != "metrics_bump"}
            for k, v in bump.items()
        },
        "weird_bt": weird,
        "weird_labels": {k: v.get("label", k) for k, v in BT_WEIRD.items() if k != "none"},
    }, indent=2))


if __name__ == "__main__":
    main()
