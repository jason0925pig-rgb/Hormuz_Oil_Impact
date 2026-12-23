#!/usr/bin/env python3
"""
Generate 2 clean, minimal presentation figures tailored for a 4-minute COMP0212 talk:
  1. fig_simple1_macro_relationship.png: Only 2 lines (Hormuz tankers vs Dubai oil price, 2025-2026)
  2. fig_simple2_zoom_delay_and_noise.png: Zoomed 45-day window (Feb 20 - Apr 5, 2026) showing
     observed lag (Mar 2 drop -> Mar 19 peak), DDE model curve, and Monte Carlo noise band.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_modeling_and_plots as core

FIG_DIR = core.FIG_DIR

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11.5,
        "axes.titlesize": 13.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 11.5,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 10.5,
        "figure.titlesize": 15.5,
        "figure.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
        "savefig.dpi": 280,
        "savefig.bbox": "tight",
    }
)


def main():
    df, _, _ = core.load_aligned_data()
    u, s_bdti, p_obs, _, _, p_base = core.build_inputs(df)

    # Load calibrated DDE parameters from model_metrics_summary.json
    metrics = json.loads((core.OUT_DIR / "model_metrics_summary.json").read_text(encoding="utf-8"))
    # Use the saved calibration rather than fitting the delay model again.
    p_dde = np.array(metrics["dde_best"]["params"], dtype=float)
    best_tau_fb = int(metrics["dde_best"]["tau_fb"])

    # Run deterministic DDE + 500-run SDDE Monte Carlo
    _, P_dde = core.simulate_dde(p_dde, u, s_bdti, p_obs[0], tau_ship=3, tau_fb=best_tau_fb)
    err_dde = p_obs - P_dde
    crisis_mask = df.index >= pd.Timestamp("2026-02-28")
    kappa_eff = float(p_dde[2])
    ou_factor = np.sqrt(max(1e-4, 1.0 - (1.0 - kappa_eff) ** 2))
    sig_pre = float(np.std(err_dde[~crisis_mask])) * ou_factor
    sig_cri = float(np.std(err_dde[crisis_mask])) * ou_factor
    sigma_schedule = np.where(crisis_mask, sig_cri, sig_pre)

    rng = np.random.default_rng(202612)
    mc_paths = np.zeros((500, len(u)))
    for i in range(500):
        _, mc_paths[i, :] = core.simulate_dde(
            p_dde,
            u,
            s_bdti,
            p_obs[0],
            tau_ship=3,
            tau_fb=best_tau_fb,
            noise_sigma=sigma_schedule,
            tau_fb_jitter_std=3.0,
            ais_noise_std=0.05,
            rng=rng,
        )
    # The band is pointwise across the 500 paths, not a simultaneous path interval.
    q025, q975 = np.percentile(mc_paths, [2.5, 97.5], axis=0)
    mc_mean = mc_paths.mean(axis=0)

    df["P_dde"] = P_dde
    df["MC_mean"] = mc_mean
    df["MC_low"] = q025
    df["MC_high"] = q975
    df["tanker_7d"] = df["n_tanker"].rolling(7, min_periods=1).mean()

    r_level = float(df["tanker_7d"].corr(df["Dubai"]))
    print("Simple1 corr(tanker_7d, Dubai):", round(r_level, 4))

    # ------------------------------------------------------------------
    # Simple Figure 1: Pure 2-line macro overview (Tankers vs Dubai Price)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 6.8), sharex=True)
    crisis_dt = pd.Timestamp("2026-02-28")

    # Top: Hormuz Tankers
    ax1.fill_between(df.index, 0, df["tanker_7d"], color="#2B6CB0", alpha=0.18)
    ax1.plot(df.index, df["tanker_7d"], color="#1B365D", lw=2.5, label="Oil Tankers Passing Strait of Hormuz (7-Day Avg)")
    ax1.axvline(crisis_dt, color="#C0392B", ls=":", lw=1.8)
    ax1.axvspan(crisis_dt, df.index[-1], color="#C0392B", alpha=0.06)
    ax1.set_ylim(0, 82)
    ax1.set_ylabel("Tankers / Day")
    ax1.set_title("A. Daily Oil Tanker Traffic Through Strait of Hormuz", loc="left")
    ax1.annotate(
        "Feb 28, 2026 Crisis\nTraffic drops -95%\n(48 -> 2 tankers/day)",
        xy=(crisis_dt, 35),
        xytext=(pd.Timestamp("2026-04-15"), 46),
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#C0392B", lw=1.2),
        arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.5),
        fontsize=10.5,
        fontweight="bold",
    )
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95)

    # Bottom: Dubai Crude Price
    ax2.plot(df.index, df["Dubai"], color="#C0392B", lw=2.4, label="Dubai Crude Futures Price (Asia / Japan-Korea Benchmark)")
    ax2.axvline(crisis_dt, color="#C0392B", ls=":", lw=1.8)
    ax2.axvspan(crisis_dt, df.index[-1], color="#C0392B", alpha=0.06)
    ax2.set_ylim(52, 152)
    ax2.set_ylabel("Oil Price (USD / bbl)")
    ax2.set_title("B. Asian Crude Oil Price Response (Strong Negative Correlation: r = {:.2f})".format(r_level), loc="left")
    ax2.annotate(
        "Price doubles after blockade\nPeak: $137.8 / bbl",
        xy=(pd.Timestamp("2026-03-19"), 137.82),
        xytext=(pd.Timestamp("2025-07-15"), 126),
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#C0392B", lw=1.2),
        arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.5),
        fontsize=10.5,
        fontweight="bold",
    )
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95)
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    fig.suptitle("Strait of Hormuz Tanker Collapse Drives Asian Crude Price Surge (2025–2026)", y=0.99)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_simple1_macro_relationship.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Simple Figure 2: Zoom-in (Feb 20 - Apr 05, 2026) showing Delay & Noise
    # ------------------------------------------------------------------
    z = df.loc["2026-02-20":"2026-04-05"].copy()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.0), sharex=True, gridspec_kw={"height_ratios": [0.85, 1.25]})

    # Top: Daily raw tanker count (shows abrupt collapse on Mar 2)
    ax1.bar(z.index, z["n_tanker"], width=0.72, color="#2B6CB0", alpha=0.82, label="Daily Tankers Transiting Hormuz (Raw Count)")
    ax1.axvline(pd.Timestamp("2026-03-02"), color="#1B365D", ls="--", lw=1.8)
    ax1.set_ylim(0, 82)
    ax1.set_ylabel("Tankers / Day")
    ax1.set_title("A. Zoom-In Window (Feb 20 – Apr 5, 2026): Tankers Drop to ~0 on March 2", loc="left")
    ax1.annotate(
        "Transit collapses to 0–1/day\n(Mar 2, 2026)",
        xy=(pd.Timestamp("2026-03-02"), 12),
        xytext=(pd.Timestamp("2026-03-07"), 52),
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#1B365D", lw=1.2),
        arrowprops=dict(arrowstyle="->", color="#1B365D", lw=1.5),
        fontsize=10,
        fontweight="bold",
    )
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95)

    # Bottom: Observed Price vs DDE Model + Monte Carlo Random Noise Envelope
    ax2.fill_between(z.index, z["MC_low"], z["MC_high"], color="#63B3ED", alpha=0.28, label="Random Noise Envelope (95% Monte Carlo Band)")
    ax2.plot(z.index, z["P_dde"], color="#1B365D", lw=2.3, ls="--", label="DDE Model Prediction (with Shipping & Feedback Delay)")
    ax2.plot(z.index, z["Dubai"], color="#C0392B", lw=2.4, marker="o", markersize=3.8, label="Observed Dubai Crude Price (with Daily Market Noise)")

    # These markers are dates in the observed series, not fitted delay parameters.
    t_drop = pd.Timestamp("2026-03-02")
    t_peak = pd.Timestamp("2026-03-19")
    ax2.axvline(t_drop, color="#1B365D", ls="--", lw=1.6)
    ax2.axvline(t_peak, color="#C0392B", ls="--", lw=1.6)

    # Horizontal double arrow showing the 17-day buildup lag from Mar 2 to Mar 19 peak
    ax2.annotate(
        "",
        xy=(t_peak, 144),
        xytext=(t_drop, 144),
        arrowprops=dict(arrowstyle="<->", color="#D95F02", lw=2.2),
    )
    ax2.text(
        pd.Timestamp("2026-03-10") + pd.Timedelta(hours=12),
        147,
        "Time Delay: ~17 Days to Peak",
        ha="center",
        va="bottom",
        color="#D95F02",
        fontsize=11,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#D95F02", lw=1.0),
    )
    ax2.annotate(
        "Price peaks at $137.8/bbl\n(Mar 19 — 17 days after closure)",
        xy=(t_peak, 137.82),
        xytext=(pd.Timestamp("2026-03-22") + pd.to_timedelta(12, unit="h"), 147),
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#C0392B", lw=1.1),
        arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.4),
        fontsize=9.5,
    )

    ax2.set_ylim(58, 168)
    ax2.set_ylabel("Oil Price (USD / bbl)")
    ax2.set_title("B. Delayed Price Buildup (~17d), DDE Trajectory & Random Noise Band", loc="left")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=9.8)
    ax2.xaxis.set_major_locator(mdates.DayLocator(interval=5))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))

    fig.suptitle("Zoom-In Evidence: Time Delay and Stochastic Volatility After the March 2026 Closure", y=0.99)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_simple2_zoom_delay_and_noise.png")
    plt.close(fig)
    print("Saved simple figures cleanly!")


if __name__ == "__main__":
    main()
