#!/usr/bin/env python3
"""
Physics-based insertion simulator for the Strata injection cell (Team CTRL), version 2.

It simulates one trial the way the real cell would run it, with the team's actual parts:

  1. phantom      3 in thick, 4 x 5 in block. Skin / fat / muscle thicknesses follow published deltoid
                  anatomy for ten body types (average man, average woman, four BMI classes per sex).
  2. ultrasound   Centrascan C109 (5 MHz, 0.5 in element) on a gel standoff, digitised by the pic0rick
                  (60 Msps, 10 bit). Echo strengths come from tissue impedances, not hand-picked numbers.
  3. plan         a simple peak picker reads the surface and the fat-muscle boundary off the A-line and
                  plans depth = boundary + 5 mm.
  4. insert       the xArm 5 moves the needle over the site (+/-0.1 mm repeatability), then the NEMA 11
                  T6x2 stage drives a 23G x 1.5 in needle. Lead error, backlash, printed-arm compliance
                  and needle length tolerance all move the true tip away from the commanded position.
  5. sense        force through the DYMH-103 load cell and ADS1256 (noise from the datasheet), depth
                  through the AMT102-V encoder on the motor shaft, both at 1 kHz.
  6. score        where the tip ended up in the tissue versus where it should be, with the error split
                  into ultrasound, surface, hardware, tissue and reach terms.

Every number is in params.py with its source and one of five tags: datasheet, literature, derived,
setting, assumed. Nothing here is a measurement of the built robot.

Usage
  python3 simulate_insertions.py                       # 10 phantoms x 15 sites = 150 insertions
  python3 simulate_insertions.py --seed 3 --out run3
  python3 simulate_insertions.py --override my.json    # replace parameter values, e.g. after a bench test
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, hilbert
from scipy.special import j1

import params
from params import P

LAYER_NAMES = {-1: "air", 0: "skin", 1: "fat", 2: "muscle"}
PHASE_NAMES = {0: "approach", 1: "loading", 2: "cutting", 3: "dwell"}
G = 9.80665


# ----------------------------------------------------------------------------- hardware instance
def make_hardware(rng):
    """Properties of this one build: fixed for the whole dataset, drawn inside the datasheet limits."""
    ro = rng.uniform(P["loadcell.rated_output_min_mV_V"], P["loadcell.rated_output_max_mV_V"])
    uv_per_n = ro * P["adc.excitation_V"] * 1000.0 / P["loadcell.capacity_N"]
    span_uv = 4.0 * P["adc.vref_V"] / P["adc.pga"] * 1e6
    cpr = 4 * P["encoder.ppr"]
    return dict(
        lead_error_frac=rng.uniform(-1, 1) * P["stage.lead_accuracy_mm"] / P["stage.stroke_mm"],
        loadcell_rated_output_mV_V=ro,
        loadcell_uV_per_N=uv_per_n,
        loadcell_bow_frac_fs=rng.uniform(-1, 1) * P["loadcell.nonlinearity_frac_fs"],
        loadcell_gain_error=rng.normal(0, P["loadcell.cal_gain_sd"]),
        force_noise_N_rms=P["adc.noise_uV_rms"] / uv_per_n,
        force_lsb_N=span_uv / 2 ** P["adc.bits"] / uv_per_n,
        encoder_phase_rad=rng.uniform(0, 2 * np.pi),
        encoder_counts_per_rev=cpr,
        encoder_resolution_mm=P["stage.lead_mm"] / cpr,
        microstep_mm=P["stage.lead_mm"] / (360.0 / P["stage.step_deg"] * P["driver.microsteps"]),
        moving_weight_N=P["cad.moving_mass_kg"] * G,
        structure_compliance_mm_per_N=P["carriage.compliance_mm_per_N"] + P["arm.compliance_mm_per_N"],
        max_insertion_mm=P["needle.length_mm"] - P["needle.hub_clearance_mm"],
    )


# ----------------------------------------------------------------------------- phantom
def make_phantom(spec, rng):
    """One cast phantom for a body type. Lengths in mm."""
    tilt = np.tan(np.radians(rng.normal(0, P["phantom.interface_tilt_sd_deg"], (2, 2))))   # two interfaces, x and y
    cb = P["acoustic.c_batch_sd_frac"]
    ph = dict(spec)
    ph.update(
        skin_mm=max(1.0, P["skin.thickness_mm"] + rng.normal(0, P["phantom.cast_sd_skin_mm"])),
        fat_mm=max(2.0, spec["fat_nominal_mm"] + rng.normal(0, P["phantom.cast_sd_fat_mm"])),
        grad_skin_fat=tilt[0], grad_fat_muscle=tilt[1],
        c_skin=P["skin.c_m_s"] * (1 + rng.normal(0, cb)), c_fat=P["fat.c_m_s"] * (1 + rng.normal(0, cb)),
        c_muscle=P["muscle.c_m_s"] * (1 + rng.normal(0, cb)),
    )
    return ph


def layers_at(ph, xy):
    """Skin and fat thickness under a point on the phantom face (xy in mm from the face centre)."""
    z1 = ph["skin_mm"] + float(ph["grad_skin_fat"] @ xy)
    z2 = ph["skin_mm"] + ph["fat_mm"] + float(ph["grad_fat_muscle"] @ xy)
    z1 = max(z1, 0.8)
    z2 = max(z2, z1 + 1.5)
    return z1, z2 - z1


def site_grid():
    """The 15 insertion sites: a 5 x 3 grid on the phantom face, inset from the edges, in mm."""
    nx, ny, m = int(P["phantom.sites_x"]), int(P["phantom.sites_y"]), P["phantom.site_margin_mm"]
    xs = np.linspace(-P["phantom.length_mm"] / 2 + m, P["phantom.length_mm"] / 2 - m, nx)
    ys = np.linspace(-P["phantom.width_mm"] / 2 + m, P["phantom.width_mm"] / 2 - m, ny)
    return [np.array([x, y]) for y in ys for x in xs]


# ----------------------------------------------------------------------------- ultrasound
def pulse_sigma():
    """Envelope width (s) of a Gaussian pulse with the transducer's -6 dB fractional bandwidth."""
    sigma_f = P["us.frac_bandwidth"] * P["us.f0_Hz"] / 2.355
    return 1.0 / (2 * np.pi * sigma_f)


def aperture_factor(theta_rad):
    """
    Pulse-echo amplitude from a flat reflector tilted by theta, for a circular piston of the element
    diameter: |2 J1(x) / x| with x = k D sin(theta). The whole phantom sits in the near field of a
    12.7 mm, 5 MHz element, so a degree of tilt costs most of the echo.
    """
    x = 2 * np.pi * P["us.f0_Hz"] / 1540.0 * (P["us.element_mm"] * 1e-3) * np.sin(theta_rad)
    return 1.0 if abs(x) < 1e-6 else float(abs(2 * j1(x) / x))


def simulate_aline(ph, xy, align, standoff_mm, c_standoff, rng):
    """RF A-line (ADC full scale = 1) and the true echo time of each interface."""
    fs, n, f0 = P["us.fs_Hz"], int(P["us.n_samples"]), P["us.f0_Hz"]
    t = np.arange(n) / fs
    sigma = pulse_sigma()
    kt = np.arange(-40, 41) / fs
    pulse = np.exp(-kt ** 2 / (2 * sigma ** 2)) * np.cos(2 * np.pi * f0 * kt)
    skin_mm, fat_mm = layers_at(ph, xy)
    muscle_mm = P["phantom.thickness_mm"] - skin_mm - fat_mm

    layers = [("standoff", standoff_mm, c_standoff, 0.0, 0.0),
              ("skin", skin_mm, ph["c_skin"], P["skin.atten_dB_cm_MHz"], P["skin.speckle_rms"]),
              ("fat", fat_mm, ph["c_fat"], P["fat.atten_dB_cm_MHz"], P["fat.speckle_rms"]),
              ("muscle", muscle_mm, ph["c_muscle"], P["muscle.atten_dB_cm_MHz"], P["muscle.speckle_rms"])]
    refl = [P["refl.standoff_skin"], P["refl.skin_fat"], P["refl.fat_muscle"], P["refl.muscle_tray"]]
    tilts = [np.hypot(*align), np.hypot(*(np.arctan(ph["grad_skin_fat"]) + align)),
             np.hypot(*(np.arctan(ph["grad_fat_muscle"]) + align)), np.hypot(*align)]

    rf, scat = np.zeros(n), np.zeros(n)
    t_edge, db, through, echo_t, echo_amp = 0.0, 0.0, 1.0, {}, {}
    for (name, d_mm, c, att, bs), r, th in zip(layers, refl, tilts):
        dt_layer = 2 * d_mm * 1e-3 / c
        db_layer = 2 * (d_mm / 10) * att * (f0 / 1e6)
        i0, i1 = int(t_edge * fs), min(int((t_edge + dt_layer) * fs), n)
        if i1 > i0 and bs > 0:
            frac = np.linspace(0, 1, i1 - i0)
            scat[i0:i1] = rng.normal(0, bs, i1 - i0) * through * 10 ** (-(db + frac * db_layer) / 20)
        t_edge += dt_layer
        db += db_layer
        amp = r * through * 10 ** (-db / 20) * aperture_factor(th)
        echo_t[name], echo_amp[name] = t_edge, amp
        rf += amp * np.exp(-(t - t_edge) ** 2 / (2 * sigma ** 2)) * np.cos(2 * np.pi * f0 * (t - t_edge))
        through *= (1 - r ** 2)                              # two-way transmission loss at this interface
    rf += np.convolve(scat, pulse, mode="same")

    # standoff reverberation: surface echo bounces off the transducer face and returns once more
    t_rev = 2 * echo_t["standoff"]
    a_rev = echo_amp["standoff"] * P["us.face_reflectivity"] * P["refl.standoff_skin"]
    rf += a_rev * np.exp(-(t - t_rev) ** 2 / (2 * sigma ** 2)) * np.cos(2 * np.pi * f0 * (t - t_rev))
    rf += P["us.main_bang_amp"] * np.exp(-t / P["us.main_bang_tau_s"]) * np.cos(2 * np.pi * f0 * t)
    rf += rng.normal(0, P["us.noise_rms"], n)
    full = 2 ** (int(P["us.adc_bits"]) - 1) - 1
    rf = np.round(np.clip(P["us.rx_gain"] * rf, -1, 1) * full) / full
    return rf.astype(np.float32), echo_t, echo_amp


def estimate_boundary(rf):
    """
    Baseline planner. Returns (boundary depth below the surface in mm or nan, snr, surface echo time in s).
    It assumes one speed of sound for all tissue and it does fail on weak or tilted boundaries.
    """
    fs, f0, c = P["us.fs_Hz"], P["us.f0_Hz"], P["planner.c_assumed_m_s"]
    t = np.arange(len(rf)) / fs
    env = np.abs(hilbert(rf))
    env = np.convolve(env, np.ones(7) / 7, mode="same")
    dead = int(5e-6 * fs)
    peaks, _ = find_peaks(env[dead:], height=0.4 * env[dead:].max(), distance=int(0.4e-6 * fs))
    i_s = dead + int(peaks[0]) if len(peaks) else dead + int(np.argmax(env[dead:]))   # surface = first strong echo
    depth = (t - t[i_s]) * c / 2 * 1e3
    win = (depth > 4.0) & (depth < 36.0)
    if not win.any():
        return np.nan, 0.0, t[i_s]
    floor = np.median(env[-int(10e-6 * fs):])                 # receiver noise, from the end of the record
    pk, _ = find_peaks(np.where(win, env, 0.0), height=4.0 * floor, distance=int(0.4e-6 * fs))
    if len(pk) == 0:
        return np.nan, 0.0, t[i_s]
    comp = env[pk] * 10 ** (0.6 * (f0 / 1e6) * 2 * depth[pk] / 10 / 20)                # undo typical attenuation
    best = pk[int(np.argmax(comp))]
    return float(depth[best]), float(env[best] / floor), t[i_s]


# ----------------------------------------------------------------------------- stage motion
def motion_profile(travel_mm, hw):
    """Commanded stage position (mm) at the logging rate: trapezoidal speed, quantised to microsteps."""
    v, a, dt = P["motion.speed_mm_s"], P["motion.accel_mm_s2"], 1.0 / P["adc.rate_sps"]
    ta = v / a
    if travel_mm < a * ta ** 2:                                  # too short to reach full speed
        ta = np.sqrt(travel_mm / a)
        v = a * ta
    t_cruise = (travel_mm - a * ta ** 2) / v
    t_move = 2 * ta + t_cruise
    t = np.arange(int(np.ceil(t_move / dt)) + 1 + int(P["motion.dwell_s"] / dt)) * dt
    q = np.where(t < ta, 0.5 * a * t ** 2,
                 np.where(t < ta + t_cruise, 0.5 * a * ta ** 2 + v * (t - ta),
                          travel_mm - 0.5 * a * np.clip(t_move - t, 0, None) ** 2))
    acc = np.where(t < ta, a, np.where((t >= ta + t_cruise) & (t < t_move), -a, 0.0))
    q = np.round(q / hw["microstep_mm"]) * hw["microstep_mm"]
    return t, q, acc, t_move


# ----------------------------------------------------------------------------- needle in tissue
def make_tissue(skin_mm, fat_mm, rng):
    """Mechanical properties along one needle track. Returns lookups in material depth (mm)."""
    cv = P["tissue.site_cv"]

    def scat(x, c=cv):
        """Scale x by a random log-normal factor (tissue-to-tissue variation)."""
        return x * float(np.exp(rng.normal(0, c)))

    edges = np.array([0.0, skin_mm, skin_mm + fat_mm, P["phantom.thickness_mm"]])
    cut = np.array([scat(P["skin.cut_N"]), scat(P["fat.cut_N"]), scat(P["muscle.cut_N"])])
    mu = np.array([scat(P["skin.friction_N_mm"]), scat(P["fat.friction_N_mm"]), scat(P["muscle.friction_N_mm"])])
    grid = np.arange(0.0, 60.0, 0.05)
    w = rng.normal(0, 1, len(grid))
    ks = P["tissue.cut_fluct_corr_mm"] / 0.05
    kern = np.exp(-0.5 * (np.arange(-4 * ks, 4 * ks + 1) / ks) ** 2)
    w = np.convolve(w, kern / kern.sum(), mode="same")
    fluct = 1.0 + P["tissue.cut_fluct_cv"] * w / w.std()
    return dict(
        edges=edges, cut=cut, mu=mu, grid=grid, fluct=fluct,
        cum_cut=np.concatenate([[0.0], np.cumsum(cut * np.diff(edges))]),
        cum_mu=np.concatenate([[0.0], np.cumsum(mu * np.diff(edges))]),
        k1=scat(P["tissue.k1_N_mm"]), k2=scat(P["tissue.k2_N_mm2"]),
        puncture=scat(P["skin.puncture_N"], P["skin.puncture_cv"]),
    )


def required_force(ts, d):
    """Force needed to keep cutting with the tip at material depth d: bevel-averaged cutting + shaft friction."""
    lb = P["needle.bevel_len_mm"]
    c_hi = np.interp(d, ts["edges"], ts["cum_cut"])
    c_lo = np.interp(max(d - lb, 0.0), ts["edges"], ts["cum_cut"])
    cutting = (c_hi - c_lo) / lb * np.interp(d, ts["grid"], ts["fluct"])
    return cutting + np.interp(d, ts["edges"], ts["cum_mu"])


def simulate_insertion(ts, travel_cmd, gap_true, hw, rng):
    """
    Drive the stage `travel_cmd` mm and log at 1 kHz.

      q        commanded stage travel (what the motor does)
      x        true tip position, mm below the resting skin surface
      d        tip position inside the tissue (material depth). This is the clinically relevant depth.
      x - d    how far the tissue is pushed ahead of the tip. One lumped spring, F = k1 u + k2 u^2.

    Before the skin punctures the tip only pushes (d = 0). After that the tip advances through the
    tissue whenever the spring force exceeds what is needed to cut and slide at the current depth.
    """
    dt = 1.0 / P["adc.rate_sps"]
    t, q, acc, t_move = motion_profile(travel_cmd, hw)
    n = len(t)
    b, rfrac, rtau = P["tissue.cut_viscous_N_s_mm"], P["tissue.relax_fraction"], P["tissue.relax_tau_s"]
    k1, k2 = ts["k1"], ts["k2"]
    x_arr, d_arr, f_arr = np.zeros(n), np.zeros(n), np.zeros(n)
    layer, phase = np.full(n, -1, np.int8), np.zeros(n, np.int8)
    punctured, flipped, d, f_prev = False, False, 0.0, 0.0
    t_punct, t_contact = np.nan, np.nan

    for i in range(n):
        moving = t[i] < t_move
        if f_prev > hw["moving_weight_N"]:                    # needle force lifts the nut off its loaded flank
            flipped = True
        elif f_prev < 0.9 * hw["moving_weight_N"]:
            flipped = False
        carriage = q[i] * (1 + hw["lead_error_frac"]) - (P["stage.backlash_mm"] if flipped else 0.0)
        x = carriage - hw["structure_compliance_mm_per_N"] * f_prev - gap_true
        relax = 1.0 if moving else rfrac + (1 - rfrac) * np.exp(-(t[i] - t_move) / rtau)

        if not punctured:
            u = max(0.0, x)
            f = (k1 * u + k2 * u * u) * relax
            if u > 0 and np.isnan(t_contact):
                t_contact = t[i]
            if moving and f >= ts["puncture"]:
                punctured, t_punct = True, t[i]
            phase[i] = 3 if not moving else (1 if u > 0 else 0)
        else:
            u = max(0.0, x - d)
            f_el = (k1 * u + k2 * u * u) * relax
            excess = f_el - required_force(ts, d)
            cutting = excess > 0
            if cutting:
                d = min(d + excess / b * dt, x)
                u = max(0.0, x - d)
                f_el = (k1 * u + k2 * u * u) * relax
            f = f_el
            layer[i] = min(int(np.searchsorted(ts["edges"], d, side="right") - 1), 2)
            phase[i] = 3 if not moving else (2 if cutting else 1)
        x_arr[i], d_arr[i], f_arr[i] = x, (d if punctured else min(x, 0.0)), f
        f_prev = f

    # ---- encoder: reads the motor shaft, so it sees none of the lead error, backlash or deflection
    lead = P["stage.lead_mm"]
    enc_err = np.radians(P["encoder.accuracy_deg"]) / (2 * np.pi) * lead * np.sin(2 * np.pi * q / lead + hw["encoder_phase_rad"])
    stage_meas = np.round((q + enc_err) / hw["encoder_resolution_mm"]) * hw["encoder_resolution_mm"]

    # ---- load cell + ADS1256
    fs_n = P["loadcell.capacity_N"]
    f_sense = f_arr - P["cad.mass_below_load_cell_kg"] * acc * 1e-3            # inertia of the parts hanging off the cell
    f_sense = f_sense * (1 + hw["loadcell_gain_error"]) + 4 * hw["loadcell_bow_frac_fs"] * fs_n * (f_sense / fs_n) * (1 - f_sense / fs_n)
    noise = rng.normal(0, hw["force_noise_N_rms"], n) + rng.normal(0, P["force.vibration_N_rms"], n) * (t < t_move)
    tare = rng.normal(0, hw["force_noise_N_rms"] / np.sqrt(200))               # 200-sample tare before the move
    f_meas = np.round((f_sense + noise + tare) / hw["force_lsb_N"]) * hw["force_lsb_N"]

    return dict(
        t=t.astype(np.float32), stage_mm=stage_meas.astype(np.float32), force_N=f_meas.astype(np.float32),
        tip_depth_mm=d_arr.astype(np.float32), tip_space_mm=x_arr.astype(np.float32),
        force_true_N=f_arr.astype(np.float32), layer=layer, phase=phase,
        final_depth=float(d_arr[-1]), final_space=float(x_arr[-1]), punctured=punctured,
        t_contact=t_contact, t_puncture=t_punct, t_move=float(t_move), peak_force=float(f_arr.max()),
        backlash_taken_up=bool(f_arr.max() > hw["moving_weight_N"]),
    )


# ----------------------------------------------------------------------------- one episode
def run_episode(idx, ph, site_idx, xy_nominal, needle, hw, rng):
    """Simulate one insertion at one site: scan with ultrasound, plan the depth, insert, and record signals and labels."""
    rep = P["arm.repeatability_mm"]
    xy_probe = xy_nominal + rng.normal(0, P["camera.site_xy_sd_mm"], 2)
    xy_needle = xy_probe + rng.uniform(-rep, rep, 2)
    c_standoff = P["standoff.c_m_s"] * (1 + rng.normal(0, 0.003))

    # ---- scan and plan. If no boundary shows up the probe is re-seated and the scan repeated.
    for scan in range(1, int(P["planner.max_scans"]) + 1):
        align = np.radians(rng.normal(0, P["arm.probe_align_sd_deg"], 2))
        standoff = P["standoff.thickness_mm"] + rng.uniform(-1, 1) * P["standoff.thickness_tol_mm"]
        rf, echo_t, echo_amp = simulate_aline(ph, xy_probe, align, standoff, c_standoff, rng)
        est, snr, t_surf = estimate_boundary(rf)
        if np.isfinite(est):
            break
    detected = bool(np.isfinite(est))
    boundary_used = est if detected else P["planner.fallback_boundary_mm"]
    margin = P["planner.margin_mm"]
    planned = min(boundary_used + margin, hw["max_insertion_mm"])
    gap_est = t_surf * P["standoff.c_m_s"] / 2 * 1e3 + P["cad.probe_ahead_of_tip_mm"]
    travel_cmd = min(gap_est + planned, P["stage.stroke_mm"])

    # ---- what is really there
    gap_true = (standoff + P["cad.probe_ahead_of_tip_mm"] + rng.uniform(-rep, rep) + rng.uniform(-rep, rep)
                - needle["length_dev_mm"])
    skin_mm, fat_mm = layers_at(ph, xy_needle)
    boundary_true = skin_mm + fat_mm
    ts = make_tissue(skin_mm, fat_mm, rng)
    ins = simulate_insertion(ts, travel_cmd, gap_true, hw, rng)

    # ---- score, and split the error into its causes (the five terms add up to the total)
    target = boundary_true + margin
    lb = P["needle.bevel_len_mm"]
    err = dict(
        err_ultrasound_mm=boundary_used - boundary_true,
        err_reach_mm=travel_cmd - (gap_est + boundary_used + margin),
        err_surface_mm=gap_est - gap_true,
        err_hardware_mm=(ins["final_space"] + gap_true) - travel_cmd,
        err_tissue_mm=ins["final_depth"] - ins["final_space"],
    )
    placement = ins["final_depth"] - target
    assert abs(sum(err.values()) - placement) < 1e-6
    meta = dict(
        episode=idx, phantom=ph["id"], sex=ph["sex"], body_type=ph["body_type"], bmi=ph["bmi"],
        site=site_idx, site_x_mm=xy_needle[0], site_y_mm=xy_needle[1], needle_id=needle["id"],
        # ---- labels
        target_depth_mm=target, final_tip_depth_mm=ins["final_depth"], placement_error_mm=placement,
        tip_in_muscle=bool(ins["final_depth"] > boundary_true),
        bevel_in_muscle=bool(ins["final_depth"] - lb > boundary_true),
        reachable=bool(target <= hw["max_insertion_mm"]),
        skin_true_mm=skin_mm, fat_true_mm=fat_mm, boundary_true_mm=boundary_true,
        **err,
        # ---- what the baseline planner did
        us_detected=detected, us_scans=scan, us_boundary_est_mm=est, us_snr=snr, planned_depth_mm=planned,
        gap_est_mm=gap_est, gap_true_mm=gap_true, commanded_travel_mm=travel_cmd,
        # ---- events and checks
        skin_punctured=ins["punctured"], t_contact_s=ins["t_contact"], t_puncture_s=ins["t_puncture"],
        t_stop_s=ins["t_move"], peak_force_N=ins["peak_force"], backlash_taken_up=ins["backlash_taken_up"],
        final_tip_space_mm=ins["final_space"], n_samples=len(ins["t"]),
        # ---- trial conditions
        standoff_mm=standoff, needle_length_dev_mm=needle["length_dev_mm"],
        probe_tilt_deg=float(np.degrees(np.hypot(*align))),
        echo_surface_us=echo_t["standoff"] * 1e6, echo_skin_fat_us=echo_t["skin"] * 1e6,
        echo_fat_muscle_us=echo_t["fat"] * 1e6, echo_fat_muscle_amp=abs(echo_amp["fat"]),
        k1_N_mm=ts["k1"], k2_N_mm2=ts["k2"], puncture_N=ts["puncture"],
        cut_skin_N=ts["cut"][0], cut_fat_N=ts["cut"][1], cut_muscle_N=ts["cut"][2],
        fric_skin_N_mm=ts["mu"][0], fric_fat_N_mm=ts["mu"][1], fric_muscle_N_mm=ts["mu"][2],
    )
    return meta, rf, ins


def new_needle(i, rng):
    """Draw one needle with its manufacturing length error (within the ISO tolerance)."""
    lo, hi = -P["needle.length_tol_minus_mm"], P["needle.length_tol_plus_mm"]
    return dict(id=i, length_dev_mm=float(np.clip(rng.normal(0, P["needle.length_sd_mm"]), lo, hi)))


def main():
    """Command-line entry point: build the phantoms, run every insertion, and write the dataset folder."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=7, help="phantom casting and trial randomness")
    ap.add_argument("--hardware-seed", type=int, default=1, help="draws this build's fixed properties")
    ap.add_argument("--out", type=str, default="dataset")
    ap.add_argument("--override", type=str, default=None, help="JSON file of {parameter key: value}")
    ap.add_argument("--csv-examples", type=int, default=5, help="also write this many episodes as CSV")
    ap.add_argument("--random-phantoms", type=int, default=0,
                    help="instead of the ten body types, draw this many phantoms with random sex, BMI and age")
    ap.add_argument("--sites-per-phantom", type=int, default=0, help="use a random subset of the 15 sites (0 = all)")
    args = ap.parse_args()

    overrides = params.apply_overrides(args.override) if args.override else []
    out = Path(args.out)
    (out / "example_traces").mkdir(parents=True, exist_ok=True)
    hw = make_hardware(np.random.default_rng(args.hardware_seed))
    rng = np.random.default_rng(args.seed)
    specs = (params.random_phantom_specs(args.random_phantoms, rng) if args.random_phantoms
             else params.phantom_specs())
    phantoms = [make_phantom(s, rng) for s in specs]
    grid = site_grid()

    metas, rfs, eps, needle, idx = [], [], [], None, 0
    for ph in phantoms:
        site_ids = (sorted(rng.choice(len(grid), args.sites_per_phantom, replace=False))
                    if args.sites_per_phantom else range(len(grid)))
        for s in site_ids:
            xy = grid[s]
            if idx % int(P["needle.insertions_per_needle"]) == 0:
                needle = new_needle(idx // int(P["needle.insertions_per_needle"]), rng)
            m, rf, ins = run_episode(idx, ph, s, xy, needle, hw, rng)
            metas.append(m), rfs.append(rf), eps.append(ins)
            idx += 1
    n = idx
    df = pd.DataFrame(metas)
    df.to_csv(out / "episodes.csv", index=False, float_format="%.5g")

    pd.DataFrame([dict(
        phantom=ph["id"], sex=ph["sex"], body_type=ph["body_type"], bmi=ph["bmi"], basis=ph["basis"],
        fat_nominal_mm=ph["fat_nominal_mm"], fat_as_cast_mm=ph["fat_mm"], skin_as_cast_mm=ph["skin_mm"],
        muscle_as_cast_mm=P["phantom.thickness_mm"] - ph["skin_mm"] - ph["fat_mm"],
        tilt_skin_fat_deg=float(np.degrees(np.arctan(np.hypot(*ph["grad_skin_fat"])))),
        tilt_fat_muscle_deg=float(np.degrees(np.arctan(np.hypot(*ph["grad_fat_muscle"])))),
        c_skin_m_s=ph["c_skin"], c_fat_m_s=ph["c_fat"], c_muscle_m_s=ph["c_muscle"],
    ) for ph in phantoms]).to_csv(out / "phantoms.csv", index=False, float_format="%.5g")

    checks = dict(
        peak_needle_force_N=float(df["peak_force_N"].max()),
        stage_rated_vertical_load_N=P["stage.max_vertical_load_N"],
        stage_thrust_at_holding_torque_N=P["stage.thrust_at_holding_torque_N"],
        needle_buckling_load_tip_free_N=P["needle.buckling_load_free_N"],
        needle_buckling_load_tip_in_tissue_N=P["needle.buckling_load_pinned_N"],
        longest_commanded_travel_mm=float(df["commanded_travel_mm"].max()),
        stage_stroke_mm=P["stage.stroke_mm"],
    )
    with open(out / "hardware_instance.json", "w") as f:
        json.dump(dict(hardware=hw, checks=checks, overrides=overrides,
                       seed=args.seed, hardware_seed=args.hardware_seed), f, indent=2)
    params.write_provenance(out / "parameter_provenance.csv", overrides)

    T = max(len(e["t"]) for e in eps)

    def pad(key, fill, dtype):
        """Stack variable-length signals from every episode into one array, padded with fill."""
        a = np.full((n, T), fill, dtype=dtype)
        for i, e in enumerate(eps):
            a[i, :len(e[key])] = e[key]
        return a

    np.savez_compressed(
        out / "dataset.npz",
        # ---- model inputs: what the real cell records
        us_rf=np.stack(rfs), us_time_us=(np.arange(int(P["us.n_samples"])) / P["us.fs_Hz"] * 1e6).astype(np.float32),
        time_s=pad("t", np.nan, np.float32), stage_mm=pad("stage_mm", np.nan, np.float32),
        force_N=pad("force_N", np.nan, np.float32), n_samples=df["n_samples"].to_numpy(np.int32),
        # ---- ground truth: only the simulator knows these
        tip_depth_mm=pad("tip_depth_mm", np.nan, np.float32), tip_space_mm=pad("tip_space_mm", np.nan, np.float32),
        force_true_N=pad("force_true_N", np.nan, np.float32),
        layer=pad("layer", -2, np.int8), phase=pad("phase", -2, np.int8),
        placement_error_mm=df["placement_error_mm"].to_numpy(np.float32),
        target_depth_mm=df["target_depth_mm"].to_numpy(np.float32),
        final_tip_depth_mm=df["final_tip_depth_mm"].to_numpy(np.float32),
        boundary_true_mm=df["boundary_true_mm"].to_numpy(np.float32),
        tip_in_muscle=df["tip_in_muscle"].to_numpy(bool), bevel_in_muscle=df["bevel_in_muscle"].to_numpy(bool),
        phantom=df["phantom"].to_numpy(str),
    )
    for i in np.linspace(0, n - 1, min(args.csv_examples, n)).astype(int):
        e = eps[i]
        pd.DataFrame(dict(time_s=e["t"], stage_mm=e["stage_mm"], force_N=e["force_N"], tip_depth_mm=e["tip_depth_mm"],
                          tip_space_mm=e["tip_space_mm"], layer=e["layer"], phase=e["phase"])
                     ).to_csv(out / "example_traces" / f"episode_{i:03d}_force.csv", index=False, float_format="%.6g")
        pd.DataFrame(dict(time_us=np.arange(int(P["us.n_samples"])) / P["us.fs_Hz"] * 1e6, rf=rfs[i])
                     ).to_csv(out / "example_traces" / f"episode_{i:03d}_ultrasound.csv", index=False, float_format="%.5g")

    e = df["placement_error_mm"]
    print(f"{n} insertions on {len(phantoms)} phantoms -> {out}/")
    print(f"  hardware: force noise {hw['force_noise_N_rms'] * 1e3:.1f} mN rms, encoder {hw['encoder_resolution_mm'] * 1e3:.2f} um/count, "
          f"microstep {hw['microstep_mm'] * 1e3:.3f} um, structure {hw['structure_compliance_mm_per_N']:.3f} mm/N")
    print(f"  ultrasound found a boundary in {df['us_detected'].sum()} of {n}")
    print(f"  placement error: mean {e.mean():+.2f} mm, sd {e.std():.2f}, min {e.min():+.1f}, max {e.max():+.1f}")
    print(f"  within 1 mm: {(e.abs() <= 1).mean() * 100:.0f} %   within 2 mm: {(e.abs() <= 2).mean() * 100:.0f} %   "
          f"tip in muscle: {df['tip_in_muscle'].mean() * 100:.0f} %   whole bevel in muscle: {df['bevel_in_muscle'].mean() * 100:.0f} %")
    print("  mean error by cause (mm): " + ", ".join(
        f"{k[4:-3]} {df[k].mean():+.2f}" for k in ["err_ultrasound_mm", "err_reach_mm", "err_surface_mm", "err_hardware_mm", "err_tissue_mm"]))
    print(f"  peak needle force {checks['peak_needle_force_N']:.2f} N (stage rated {checks['stage_rated_vertical_load_N']:.1f} N), "
          f"longest travel {checks['longest_commanded_travel_mm']:.1f} of {P['stage.stroke_mm']:.0f} mm")


if __name__ == "__main__":
    main()
