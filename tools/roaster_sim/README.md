# SR800 roast simulator

Discrete-time plant fitted from Artisan logs #8–#30:

`RoR ≈ gh·H(t−10s) + gf·F(t−30s) + c + gbt·BT`

## Run

```bash
cd tools/roaster_sim
python3 run_sim.py --controller airpath
python3 run_sim.py --controller open_loop --fan-bump-at 300 --fan-bump 5 --csv /tmp/ol.csv
python3 run_sim.py --compare-bump
```

Controllers: `open_loop`, `pid_heat`, `airpath`.

## AIRPATH

- `θ = H − k·F` tracks RoR target
- `φ = F` tracks airflow prior (+ optional bump)
- Allocate `H = θ + k·φ`
