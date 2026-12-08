# SR800 roast simulator

Discrete-time plant fitted from Artisan logs #8–#30:

`RoR ≈ gh·H(t−10s) + gf·F(t−30s) + c + gbt·BT`

**Sim time `t=0` is the turning point**, not charge. The charge crash
(300°F → ~170°F) in logs is probe + cold beans, not RoR dynamics.

## Controllers

| Name | Role |
|------|------|
| `open_loop` | Replay median heat/fan priors |
| `pid_heat` | RoR PID on heat, fan on prior |
| `airpath` | RoR → θ, fan → φ, `H=θ+kφ` |
| **`track`** | **Tuned BT+RoR → θ + AIRPATH allocation** (default to beat) |

### Proof (`track` vs `open_loop`, nominal plant)

| | BT RMSE | RoR RMSE |
|--|---------|----------|
| open_loop | 8.31 °F | 3.52 °F/min |
| **track** | **4.20 °F (−49%)** | **2.71 °F/min (−23%)** |

Also wins with ±15°F TP offset and ±20% plant gain mismatch.

## Weird BT stress tests

`--weird` injects ugly BT events; `--compare-weird` scores open_loop vs track.

| Scenario | What happens |
|----------|----------------|
| `cold_dump` | Plant BT −22°F @ 90s |
| `hot_spike` | Plant BT +28°F @ 150s |
| `moisture_stall` | Force RoR≈0.5 for 50s |
| `runaway` | RoR +12°F/min for 40s |
| `probe_glitch` | Measured BT +35°F for 12s (plant fine) |
| `stuck_probe` | Freeze measured BT for 60s |
| `wiggle` | ±10°F sine on measured BT |

## Run

```bash
cd tools/roaster_sim
python3 run_sim.py --controller track
python3 run_sim.py --controller open_loop --fan-bump-at 240 --fan-bump 5
python3 run_sim.py --compare-bump
python3 run_sim.py --weird cold_dump --controller track
python3 run_sim.py --compare-weird
python3 prove.py
```
