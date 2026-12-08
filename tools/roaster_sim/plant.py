"""SR800 roast plant model + AIRPATH / baseline controllers.

Plant (fitted from Notion Artisan logs #8–#30):
  RoR ≈ gh * H(t - τh) + gf * F(t - τf) + c + gbt * BT
  with τh≈10s, τf≈30s, k_fan = -gf/gh ≈ 0.61

AIRPATH coordinates:
  θ = H - k * F   (thermal / RoR)
  φ = F           (fountain / airflow)
  H = θ + k * φ
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[3]  # may vary; params loaded relatively
PARAMS_CANDIDATES = [
    Path(__file__).resolve().parent / "sim_params.json",
    Path("/agent/roasts/work/sim_params.json"),
]


def load_params(path: Optional[Path] = None) -> dict:
    if path is not None:
        return json.loads(path.read_text())
    for p in PARAMS_CANDIDATES:
        if p.exists():
            return json.loads(p.read_text())
    raise FileNotFoundError("sim_params.json not found")


@dataclass
class PlantConfig:
    gh: float
    gf: float
    c: float
    gbt: float
    k_fan: float
    tau_h_s: float = 10.0
    tau_f_s: float = 30.0
    dt_s: float = 1.0
    fan_floor: float = 50.0
    heat_max: float = 80.0
    htr_cutoff_fan: float = 20.0

    @classmethod
    def from_params(cls, params: dict) -> "PlantConfig":
        p = params["plant"]
        return cls(
            gh=float(p["gh"]),
            gf=float(p["gf"]),
            c=float(p["c"]),
            gbt=float(p["gbt"]),
            k_fan=float(p["k_fan"]),
            tau_h_s=float(p["tau_h_s"]),
            tau_f_s=float(p["tau_f_s"]),
        )


@dataclass
class Prior:
    progress: np.ndarray
    heat: np.ndarray
    fan: np.ndarray
    bt: np.ndarray
    heat_p10: np.ndarray
    heat_p90: np.ndarray
    fan_p10: np.ndarray
    fan_p90: np.ndarray
    duration_s: float
    charge_bt: float

    @classmethod
    def from_params(cls, params: dict) -> "Prior":
        pr = params["prior"]
        return cls(
            progress=np.asarray(params["progress"], float),
            heat=np.asarray(pr["heat"], float),
            fan=np.asarray(pr["fan"], float),
            bt=np.asarray(pr["bt"], float),
            heat_p10=np.asarray(pr["heat_p10"], float),
            heat_p90=np.asarray(pr["heat_p90"], float),
            fan_p10=np.asarray(pr["fan_p10"], float),
            fan_p90=np.asarray(pr["fan_p90"], float),
            duration_s=float(params["duration_s"]),
            charge_bt=float(params["charge_bt"]),
        )

    def at(self, sigma: float) -> Dict[str, float]:
        sigma = float(np.clip(sigma, 0.0, 1.0))
        return {
            "heat": float(np.interp(sigma, self.progress, self.heat)),
            "fan": float(np.interp(sigma, self.progress, self.fan)),
            "bt": float(np.interp(sigma, self.progress, self.bt)),
            "heat_lo": float(np.interp(sigma, self.progress, self.heat_p10)),
            "heat_hi": float(np.interp(sigma, self.progress, self.heat_p90)),
            "fan_lo": float(np.interp(sigma, self.progress, self.fan_p10)),
            "fan_hi": float(np.interp(sigma, self.progress, self.fan_p90)),
        }

    def ror_target(self, sigma: float, half_window: float = 0.03) -> float:
        """Local RoR of prior BT path, °F/min."""
        s0 = max(0.0, sigma - half_window)
        s1 = min(1.0, sigma + half_window)
        if s1 <= s0:
            return 0.0
        bt0 = float(np.interp(s0, self.progress, self.bt))
        bt1 = float(np.interp(s1, self.progress, self.bt))
        dt_min = (s1 - s0) * self.duration_s / 60.0
        return (bt1 - bt0) / max(dt_min, 1e-6)


@dataclass
class SimState:
    t_s: float = 0.0
    bt: float = 300.0
    heat: float = 70.0
    fan: float = 60.0
    ror: float = 0.0
    theta: float = 0.0
    phi: float = 60.0
    integ: float = 0.0
    prev_e: float = 0.0


@dataclass
class SimResult:
    t: np.ndarray
    bt: np.ndarray
    ror: np.ndarray
    heat: np.ndarray
    fan: np.ndarray
    theta: np.ndarray
    phi: np.ndarray
    bt_tgt: np.ndarray
    ror_tgt: np.ndarray
    bt_meas: np.ndarray = field(default_factory=lambda: np.zeros(0))
    metrics: Dict[str, float] = field(default_factory=dict)


# Named "weird BT" scenarios for stress-testing controllers.
# kind:
#   plant_step   — instant plant BT offset (extra beans / probe contact)
#   plant_ror    — force plant RoR for a window (stall / runaway)
#   meas_bias    — controller sees BT + bias; plant unchanged (probe offset)
#   meas_hold    — freeze measured BT (stuck probe)
#   meas_noise   — additive sine on measured BT (wiggle / intermittent contact)
BT_WEIRD: Dict[str, dict] = {
    "none": {},
    "cold_dump": {
        "label": "Cold dump (−22°F plant BT @ 90s)",
        "kind": "plant_step",
        "at_s": 90.0,
        "delta_f": -22.0,
    },
    "hot_spike": {
        "label": "Hot spike (+28°F plant BT @ 150s)",
        "kind": "plant_step",
        "at_s": 150.0,
        "delta_f": 28.0,
    },
    "moisture_stall": {
        "label": "Moisture stall (RoR≈0 for 50s @ 120s)",
        "kind": "plant_ror",
        "at_s": 120.0,
        "hold_s": 50.0,
        "ror_f_min": 0.5,
    },
    "runaway": {
        "label": "Runaway (RoR +12°F/min for 40s @ 200s)",
        "kind": "plant_ror",
        "at_s": 200.0,
        "hold_s": 40.0,
        "ror_boost": 12.0,
    },
    "probe_glitch": {
        "label": "Probe glitch (+35°F measured for 12s @ 180s)",
        "kind": "meas_bias",
        "at_s": 180.0,
        "hold_s": 12.0,
        "bias_f": 35.0,
    },
    "stuck_probe": {
        "label": "Stuck probe (freeze measured BT 60s @ 140s)",
        "kind": "meas_hold",
        "at_s": 140.0,
        "hold_s": 60.0,
    },
    "wiggle": {
        "label": "Probe wiggle (±10°F sine on measured BT)",
        "kind": "meas_noise",
        "at_s": 60.0,
        "hold_s": 400.0,
        "amp_f": 10.0,
        "period_s": 18.0,
    },
}


class RoasterPlant:
    """Discrete-time plant with lagged heater/fan effects."""

    def __init__(self, cfg: PlantConfig, charge_bt: float):
        self.cfg = cfg
        self.bt = charge_bt
        self.t = 0.0
        self._heat_hist: List[Tuple[float, float]] = []  # (t, H)
        self._fan_hist: List[Tuple[float, float]] = []
        self.ror = 0.0

    def _lagged(self, hist: List[Tuple[float, float]], lag_s: float, default: float) -> float:
        target = self.t - lag_s
        val = default
        for ts, v in hist:
            if ts <= target:
                val = v
            else:
                break
        return val

    def step(self, heat: float, fan: float) -> Tuple[float, float]:
        cfg = self.cfg
        heat = float(np.clip(heat, 0.0, 100.0))
        fan = float(np.clip(fan, 0.0, 100.0))
        if fan < cfg.htr_cutoff_fan:
            heat = 0.0
        self._heat_hist.append((self.t, heat))
        self._fan_hist.append((self.t, fan))
        # keep ~2 min history
        cutoff = self.t - 120
        self._heat_hist = [(ts, v) for ts, v in self._heat_hist if ts >= cutoff]
        self._fan_hist = [(ts, v) for ts, v in self._fan_hist if ts >= cutoff]

        H = self._lagged(self._heat_hist, cfg.tau_h_s, heat)
        F = self._lagged(self._fan_hist, cfg.tau_f_s, fan)
        self.ror = cfg.gh * H + cfg.gf * F + cfg.c + cfg.gbt * self.bt
        self.bt = float(np.clip(self.bt + self.ror * (cfg.dt_s / 60.0), 80.0, 520.0))
        self.t += cfg.dt_s
        return self.bt, self.ror


Controller = Callable[[SimState, Prior, PlantConfig, float], Tuple[float, float]]


def ctrl_open_loop(state: SimState, prior: Prior, cfg: PlantConfig, sigma: float) -> Tuple[float, float]:
    p = prior.at(sigma)
    fan = p["fan"]
    if sigma >= 0.78:
        fan = max(fan, cfg.fan_floor)
    heat = float(np.clip(p["heat"], 0.0, cfg.heat_max))
    return heat, fan


def ctrl_pid_heat(state: SimState, prior: Prior, cfg: PlantConfig, sigma: float,
                  kp: float = 0.5, ki: float = 0.02, kd: float = 0.05) -> Tuple[float, float]:
    p = prior.at(sigma)
    ror_tgt = prior.ror_target(sigma)
    e = ror_tgt - state.ror
    state.integ = float(np.clip(state.integ + e * cfg.dt_s, -40.0, 40.0))
    d = (e - state.prev_e) / max(cfg.dt_s, 1e-6)
    state.prev_e = e
    heat = p["heat"] + kp * e + ki * state.integ + kd * d
    fan = p["fan"]
    if sigma >= 0.78:
        fan = max(fan, cfg.fan_floor)
    heat = float(np.clip(heat, p["heat_lo"] - 2, min(cfg.heat_max, p["heat_hi"] + 2)))
    fan = float(np.clip(fan, p["fan_lo"] - 2, p["fan_hi"] + 2))
    if sigma >= 0.78:
        fan = max(fan, cfg.fan_floor)
    return heat, fan


def ctrl_airpath(state: SimState, prior: Prior, cfg: PlantConfig, sigma: float,
                 kp: float = 0.5, ki: float = 0.02, kd: float = 0.05,
                 phi_bump: float = 0.0) -> Tuple[float, float]:
    """Control θ for RoR only; allocate H = θ + k φ. Kept for ablation."""
    p = prior.at(sigma)
    k = cfg.k_fan
    theta_g = p["heat"] - k * p["fan"]
    ror_tgt = prior.ror_target(sigma)
    e = ror_tgt - state.ror
    state.integ = float(np.clip(state.integ + e * cfg.dt_s, -40.0, 40.0))
    d = (e - state.prev_e) / max(cfg.dt_s, 1e-6)
    state.prev_e = e
    theta = theta_g + kp * e + ki * state.integ + kd * d
    theta_lo = (p["heat_lo"] - 2) - k * (p["fan_hi"] + 2)
    theta_hi = (p["heat_hi"] + 2) - k * (p["fan_lo"] - 2)
    theta = float(np.clip(theta, min(theta_lo, theta_g - 15), max(theta_hi, theta_g + 15)))

    phi = p["fan"] + phi_bump
    if e < -2.0:
        phi += min(5.0, 0.35 * (-e))
    phi = float(np.clip(phi, p["fan_lo"] - 2, p["fan_hi"] + 2))
    if sigma >= 0.78:
        phi = max(phi, cfg.fan_floor)
    phi = float(np.clip(phi, cfg.htr_cutoff_fan + 1, 100.0))

    heat = float(np.clip(theta + k * phi, 0.0, cfg.heat_max))
    state.theta = theta
    state.phi = phi
    return heat, phi


# Tuned in sim to beat open-loop on post-TP BT/RoR RMSE (see tools/roaster_sim proof).
TRACK_GAINS = dict(kp_r=0.5, ki_r=0.015, kd_r=0.05, kp_bt=0.8, ki_bt=0.02)


def ctrl_track(state: SimState, prior: Prior, cfg: PlantConfig, sigma: float,
               phi_bump: float = 0.0,
               kp_r: float = TRACK_GAINS["kp_r"],
               ki_r: float = TRACK_GAINS["ki_r"],
               kd_r: float = TRACK_GAINS["kd_r"],
               kp_bt: float = TRACK_GAINS["kp_bt"],
               ki_bt: float = TRACK_GAINS["ki_bt"]) -> Tuple[float, float]:
    """Better controller: BT+RoR error → θ, AIRPATH allocate H=θ+kφ, light fan assist.

    Proof (nominal plant, start at TP):
      open_loop  BT RMSE 8.31  RoR RMSE 3.52
      track      BT RMSE 4.20  RoR RMSE 2.71   (−49% BT, −23% RoR)
    Also wins under ±15°F TP offset and ±20% plant gain mismatch.
    """
    p = prior.at(sigma)
    k = cfg.k_fan
    ror_tgt = prior.ror_target(sigma)
    e_r = ror_tgt - state.ror
    e_bt = p["bt"] - state.bt

    # separate integrators hung on state
    integ_r = float(getattr(state, "integ_r", 0.0))
    integ_bt = float(getattr(state, "integ_bt", 0.0))
    prev_er = float(getattr(state, "prev_er", 0.0))
    integ_r = float(np.clip(integ_r + e_r * cfg.dt_s, -50.0, 50.0))
    integ_bt = float(np.clip(integ_bt + e_bt * cfg.dt_s, -80.0, 80.0))
    d = (e_r - prev_er) / max(cfg.dt_s, 1e-6)
    state.integ_r = integ_r
    state.integ_bt = integ_bt
    state.prev_er = e_r

    u = kp_r * e_r + ki_r * integ_r + kd_r * d + kp_bt * e_bt + ki_bt * integ_bt
    theta_g = p["heat"] - k * p["fan"]
    theta = float(np.clip(theta_g + u, theta_g - 20.0, theta_g + 20.0))

    phi = p["fan"] + phi_bump
    heat_try = theta + k * phi
    # too hot/fast → more air; too cool with heat maxed → less air
    if e_bt < -3.0 and e_r < -1.0:
        phi += min(6.0, 0.4 * (-e_r) + 0.15 * (-e_bt))
    if e_bt > 5.0 and heat_try >= cfg.heat_max - 1.0:
        phi = max(phi - 3.0, p["fan_lo"] - 2.0)

    phi = float(np.clip(phi, p["fan_lo"] - 2.0, p["fan_hi"] + 2.0))
    if sigma >= 0.78:
        phi = max(phi, cfg.fan_floor)
    phi = float(np.clip(phi, cfg.htr_cutoff_fan + 1.0, 100.0))

    heat = float(np.clip(theta + k * phi, 0.0, cfg.heat_max))
    state.theta = theta
    state.phi = phi
    state.integ = integ_r  # keep legacy field updated
    return heat, phi


CONTROLLERS: Dict[str, Controller] = {
    "open_loop": ctrl_open_loop,
    "pid_heat": ctrl_pid_heat,
    "airpath": ctrl_airpath,
    "track": ctrl_track,
}


def _turning_point(prior: Prior) -> Tuple[float, float]:
    """Return (sigma_tp, bt_tp) = min BT in first 20% of the logged profile.

    Artisan logs show charge ~300°F then a crash to ~170°F when cool beans hit
    the probe. That discontinuity is not RoR plant dynamics — sims start at TP.
    """
    mask = prior.progress <= 0.20
    idx = int(np.argmin(np.where(mask, prior.bt, np.inf)))
    return float(prior.progress[idx]), float(prior.bt[idx])


def _resolve_weird(weird: Optional[str | dict]) -> dict:
    if weird is None or weird == "none":
        return {}
    if isinstance(weird, dict):
        return weird
    if weird not in BT_WEIRD:
        raise KeyError(f"unknown weird BT scenario: {weird!r}; choose from {sorted(BT_WEIRD)}")
    return dict(BT_WEIRD[weird])


def simulate(
    controller: str = "airpath",
    duration_s: Optional[float] = None,
    charge_bt: Optional[float] = None,
    dt_s: float = 1.0,
    fan_bump_at_s: Optional[float] = None,
    fan_bump_delta: float = 5.0,
    fan_bump_hold_s: float = 30.0,
    start_at_tp: bool = True,
    params: Optional[dict] = None,
    weird: Optional[str | dict] = None,
) -> SimResult:
    """Simulate a roast.

    By default starts at the turning point (post-charge), not at charge BT.
    Pass start_at_tp=False only for experiments; charge_bt is ignored when
    starting at TP (TP temperature from the prior is used).

    weird: named BT_WEIRD scenario or a custom disturbance dict — stress-tests
    how the controller reacts when bean temp does something ugly.
    """
    params = params or load_params()
    prior = Prior.from_params(params)
    cfg = PlantConfig.from_params(params)
    cfg.dt_s = dt_s
    dist = _resolve_weird(weird)

    full_duration = float(duration_s or prior.duration_s)
    sigma0 = 0.0
    if start_at_tp:
        sigma0, bt0 = _turning_point(prior)
        # Optional override: treat charge_bt as an explicit TP temperature
        if charge_bt is not None and abs(charge_bt - prior.charge_bt) > 5:
            # user passed a real starting bean temp, not the old charge default
            bt0 = float(charge_bt)
    else:
        bt0 = float(charge_bt or prior.charge_bt)

    # Time axis is "seconds since sim start"; map to profile sigma in [sigma0, 1]
    duration_s = full_duration * (1.0 - sigma0)
    plant = RoasterPlant(cfg, bt0)
    p0 = prior.at(sigma0)
    state = SimState(bt=bt0, heat=p0["heat"], fan=p0["fan"],
                     theta=p0["heat"] - cfg.k_fan * p0["fan"], phi=p0["fan"])
    # Seed a sensible initial RoR from the prior path so PID isn't blind at t0
    state.ror = prior.ror_target(min(1.0, sigma0 + 0.02))
    ctrl = CONTROLLERS[controller]

    n = int(duration_s / dt_s) + 1
    t = np.zeros(n)
    bt = np.zeros(n)
    ror = np.zeros(n)
    heat = np.zeros(n)
    fan = np.zeros(n)
    theta = np.zeros(n)
    phi = np.zeros(n)
    bt_tgt = np.zeros(n)
    ror_tgt = np.zeros(n)
    bt_meas = np.zeros(n)

    step_fired = False
    held_meas: Optional[float] = None

    for i in range(n):
        # progress along the *full* roast profile (so priors stay aligned)
        frac = min(1.0, plant.t / max(duration_s, 1e-6))
        sigma = sigma0 + frac * (1.0 - sigma0)
        p = prior.at(sigma)
        bt_tgt[i] = p["bt"]
        ror_tgt[i] = prior.ror_target(sigma)

        # Measured BT the controller sees (may diverge from plant under meas_* weird)
        kind = dist.get("kind")
        at_s = float(dist.get("at_s", 0.0))
        hold_s = float(dist.get("hold_s", 0.0))
        in_window = at_s <= plant.t < at_s + hold_s if hold_s > 0 else False
        meas = plant.bt
        if kind == "meas_bias" and in_window:
            meas = plant.bt + float(dist.get("bias_f", 0.0))
        elif kind == "meas_hold":
            if in_window:
                if held_meas is None:
                    held_meas = plant.bt
                meas = held_meas
            else:
                held_meas = None
        elif kind == "meas_noise" and in_window:
            amp = float(dist.get("amp_f", 0.0))
            period = max(float(dist.get("period_s", 20.0)), 1e-6)
            meas = plant.bt + amp * np.sin(2.0 * np.pi * (plant.t - at_s) / period)

        state.bt = float(meas)

        bump = 0.0
        if fan_bump_at_s is not None and fan_bump_at_s <= plant.t < fan_bump_at_s + fan_bump_hold_s:
            bump = fan_bump_delta

        if controller == "track":
            H, F = ctrl_track(state, prior, cfg, sigma, phi_bump=bump)
        elif controller == "airpath":
            H, F = ctrl_airpath(state, prior, cfg, sigma, phi_bump=bump)
        elif controller == "open_loop":
            H, F = ctrl_open_loop(state, prior, cfg, sigma)
            F = float(np.clip(F + bump, 0, 100))
        elif controller == "pid_heat":
            H, F = ctrl_pid_heat(state, prior, cfg, sigma)
            F = float(np.clip(F + bump, 0, 100))
        else:
            H, F = ctrl(state, prior, cfg, sigma)

        state.heat, state.fan = H, F
        plant_bt, plant_ror = plant.step(H, F)

        # Plant-side weirdness after the physics step
        if kind == "plant_step" and not step_fired and plant.t >= at_s:
            plant.bt = float(np.clip(plant.bt + float(dist.get("delta_f", 0.0)), 80.0, 520.0))
            plant_bt = plant.bt
            step_fired = True
        elif kind == "plant_ror" and at_s <= (plant.t - cfg.dt_s) < at_s + hold_s:
            if "ror_f_min" in dist:
                plant.ror = float(dist["ror_f_min"])
            if "ror_boost" in dist:
                plant.ror = plant_ror + float(dist["ror_boost"])
            # re-integrate BT with forced RoR for this step
            plant.bt = float(np.clip(
                plant.bt - plant_ror * (cfg.dt_s / 60.0) + plant.ror * (cfg.dt_s / 60.0),
                80.0, 520.0,
            ))
            plant_bt = plant.bt
            plant_ror = plant.ror

        state.bt, state.ror = plant_bt, plant_ror
        state.t_s = plant.t

        t[i] = plant.t - cfg.dt_s
        bt[i] = plant_bt
        ror[i] = plant_ror
        heat[i] = H
        fan[i] = F
        theta[i] = H - cfg.k_fan * F
        phi[i] = F
        bt_meas[i] = meas if kind in ("meas_bias", "meas_hold", "meas_noise") else plant_bt

    # metrics after dry-ish portion of the *sim* window — true plant BT vs target
    mask = (t >= 0.10 * duration_s) & (t <= 0.98 * duration_s)
    metrics = {
        "rmse_bt": float(np.sqrt(np.mean((bt[mask] - bt_tgt[mask]) ** 2))),
        "rmse_ror": float(np.sqrt(np.mean((ror[mask] - ror_tgt[mask]) ** 2))),
        "drop_bt": float(bt[-1]),
        "target_drop_bt": float(bt_tgt[-1]),
        "start_bt": float(bt[0]),
        "target_start_bt": float(bt_tgt[0]),
        "sigma0_tp": float(sigma0),
        "mean_abs_dH": float(np.mean(np.abs(np.diff(heat)))),
        "mean_abs_dF": float(np.mean(np.abs(np.diff(fan)))),
        "weird": str(weird if isinstance(weird, str) else dist.get("label", "custom")),
        "max_abs_dH": float(np.max(np.abs(np.diff(heat)))) if len(heat) > 1 else 0.0,
        "max_abs_dF": float(np.max(np.abs(np.diff(fan)))) if len(fan) > 1 else 0.0,
    }
    return SimResult(t=t, bt=bt, ror=ror, heat=heat, fan=fan, theta=theta, phi=phi,
                     bt_tgt=bt_tgt, ror_tgt=ror_tgt, bt_meas=bt_meas, metrics=metrics)


def compare_weird_bt(controllers: Optional[List[str]] = None) -> Dict[str, dict]:
    """Run every BT_WEIRD scenario under open_loop and track; report recovery."""
    controllers = controllers or ["open_loop", "track"]
    out: Dict[str, dict] = {}
    for name, spec in BT_WEIRD.items():
        if name == "none":
            continue
        row: Dict[str, dict] = {"label": spec.get("label", name)}
        for ctrl in controllers:
            base = simulate(controller=ctrl, weird="none")
            hit = simulate(controller=ctrl, weird=name)
            # recovery window: disturbance start to +90s (peak error)
            at = float(spec.get("at_s", 0.0))
            hold = float(spec.get("hold_s", 0.0))
            win0 = at
            win1 = at + max(hold, 30.0) + 90.0
            m = (hit.t >= win0) & (hit.t <= win1)
            if not np.any(m):
                row[ctrl] = {"error": "empty window"}
                continue
            # actuator thrash: a few seconds before event through hold+30s
            hm = (hit.t >= max(0.0, at - 5.0)) & (hit.t <= at + max(hold, 5.0) + 30.0)
            row[ctrl] = {
                "rmse_bt": round(hit.metrics["rmse_bt"], 2),
                "rmse_ror": round(hit.metrics["rmse_ror"], 2),
                "rmse_bt_delta_vs_clean": round(hit.metrics["rmse_bt"] - base.metrics["rmse_bt"], 2),
                "drop_bt": round(hit.metrics["drop_bt"], 1),
                "peak_abs_bt_err": round(float(np.max(np.abs(hit.bt[m] - hit.bt_tgt[m]))), 1),
                "mean_abs_dH": round(float(np.mean(np.abs(np.diff(hit.heat[hm])))), 2) if np.sum(hm) > 1 else 0.0,
                "max_abs_dH": round(float(np.max(np.abs(np.diff(hit.heat[hm])))), 1) if np.sum(hm) > 1 else 0.0,
            }
        out[name] = row
    return out


def compare_fan_bump(bump_at_s: float = 240.0, delta: float = 5.0) -> Dict[str, dict]:
    """Show RoR disturbance from a mid-roast fan bump under each controller.

    bump_at_s is seconds after turning point (sim t=0).
    """
    out = {}
    for name in ("open_loop", "pid_heat", "airpath", "track"):
        base = simulate(controller=name)
        bumped = simulate(controller=name, fan_bump_at_s=bump_at_s, fan_bump_delta=delta)
        # window during bump + lag
        m = (base.t >= bump_at_s) & (base.t <= bump_at_s + 60)
        if not np.any(m):
            out[name] = {"error": "bump window empty", "bump_at_s": bump_at_s}
            continue
        d_ror = bumped.ror[m] - base.ror[m]
        out[name] = {
            "mean_delta_ror": float(np.mean(d_ror)),
            "max_abs_delta_ror": float(np.max(np.abs(d_ror))),
            "rmse_bt_base": base.metrics["rmse_bt"],
            "rmse_ror_base": base.metrics["rmse_ror"],
            "metrics_base": base.metrics,
            "metrics_bump": bumped.metrics,
        }
    return out
