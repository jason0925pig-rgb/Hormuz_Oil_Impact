#!/usr/bin/env python3
"""
COMP0212 Modelling and Simulation — Strait of Hormuz Tanker Disruption & Oil Price Dynamics
Produces calibrated statistical lag diagnostics, coupled Delay Differential Equation (DDE)
vs. memoryless ODE ablation, 500-run Stochastic DDE Monte Carlo ensemble, sensitivity analysis,
and 5 presentation-ready figures under analysis/figures/.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import norm

# ---------------------------------------------------------------------------
# Paths & Matplotlib Global Styling (16:9 presentation quality)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "data" / "hormuz_oil_dataset.xlsx"
OUT_DIR = PROJECT_ROOT / "analysis"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5,
        "figure.titlesize": 14.5,
        "figure.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "savefig.dpi": 260,
        "savefig.bbox": "tight",
    }
)

# Colorblind-safe palette
C_NAVY = "#1B365D"
C_TEAL = "#008080"
C_ORANGE = "#D95F02"
C_RED = "#C0392B"
C_BLUE = "#2B6CB0"
C_PURPLE = "#6B46C1"
C_SLATE = "#4A5568"
C_GOLD = "#D69E2E"


# ---------------------------------------------------------------------------
# 1. Load & Align Offline Datasets
# ---------------------------------------------------------------------------
def load_aligned_data():
    with pd.ExcelFile(DATA_FILE) as xls:
        pw = pd.read_excel(xls, sheet_name="portwatch_hormuz")
        hf_t = pd.read_excel(xls, sheet_name="hifleet_hormuz_2026")
        bdti = pd.read_excel(xls, sheet_name="bdti_freight")
        dubai = pd.read_excel(xls, sheet_name="dubai_futures")
        brent = pd.read_excel(xls, sheet_name="brent_spot")
        wti = pd.read_excel(xls, sheet_name="wti_spot")
        jp = pd.read_excel(xls, sheet_name="me_to_japan_kt")
        kr = pd.read_excel(xls, sheet_name="me_to_korea_kt")

    pw["date"] = pd.to_datetime(pw["date"])
    pw = pw.set_index("date").sort_index()

    hf_t["date"] = pd.to_datetime(hf_t["date"])
    hf_t["hf_total"] = hf_t["Inbound"] + hf_t["Outbound"]
    hf_t = hf_t.set_index("date").sort_index()

    bdti["date"] = pd.to_datetime(bdti["date"])
    bdti = bdti.set_index("date")["value"].sort_index()

    dubai["date"] = pd.to_datetime(dubai["date"])
    dubai = dubai.set_index("date")["close"].sort_index()

    brent["date"] = pd.to_datetime(brent["date"])
    brent = brent.set_index("date")["DCOILBRENTEU"].sort_index()

    wti["date"] = pd.to_datetime(wti["date"])
    wti = wti.set_index("date")["DCOILWTICO"].sort_index()

    jp["date"] = pd.to_datetime(jp["date"])
    jp_m = jp.groupby(jp["date"].dt.to_period("M"))["value"].sum()

    kr["date"] = pd.to_datetime(kr["date"])
    kr_m = kr.groupby(kr["date"].dt.to_period("M"))["value"].sum()

    idx = pd.date_range("2025-01-01", "2026-12-06", freq="D")
    df = pd.DataFrame(index=idx)
    df["n_tanker"] = pw["n_tanker"]
    df["cap_dwt"] = pw["capacity_tanker"]
    df["cap_mdwt"] = pw["capacity_tanker"] / 1e6
    df["hf_tanker"] = hf_t["hf_total"]
    df["hf_outbound"] = hf_t["Outbound"]
    df["BDTI"] = bdti
    df["Dubai"] = dubai
    df["Brent"] = brent
    df["WTI"] = wti

    # Compare the two shipping sources only on days with actual overlapping records.
    overlap = df[["hf_tanker", "n_tanker", "hf_outbound"]].dropna()
    # The model uses a daily calendar, so carry values across missing days.
    df_clean = df.copy()
    for col in ["n_tanker", "cap_dwt", "cap_mdwt", "BDTI", "Dubai", "Brent", "WTI"]:
        df_clean[col] = df_clean[col].ffill().bfill()
    df_clean["Dubai_WTI"] = df_clean["Dubai"] - df_clean["WTI"]
    df_clean["Brent_WTI"] = df_clean["Brent"] - df_clean["WTI"]

    monthly_jk = pd.DataFrame({"Japan_kt": jp_m, "Korea_kt": kr_m}).fillna(0.0)
    monthly_jk.index = monthly_jk.index.to_timestamp()
    return df_clean, overlap, monthly_jk


# ---------------------------------------------------------------------------
# 2. Coupled Delay Differential Equation (DDE) Model
# ---------------------------------------------------------------------------
def build_inputs(df: pd.DataFrame):
    pre = df.loc["2025-01-01":"2025-12-31"]
    cap_base = float(pre["cap_dwt"].mean())
    bdti_base = float(pre["BDTI"].mean())
    p_base = float(pre["Dubai"].mean())

    # Normalise the trailing seven-day capacity proxy to the 2025 mean.
    u = (df["cap_dwt"].rolling(7, min_periods=1).mean() / cap_base).values
    # Freight pressure enters only when BDTI is above its reference level.
    s_bdti = np.maximum(0.0, np.log(df["BDTI"].values / bdti_base))
    p_obs = df["Dubai"].values
    return u, s_bdti, p_obs, cap_base, bdti_base, p_base


def simulate_dde(params, u, s_bdti, p0, tau_ship: int, tau_fb: int,
                 noise_sigma=0.0, tau_fb_jitter_std: float = 0.0,
                 ais_noise_std: float = 0.0, rng: np.random.Generator = None):
    """
    Euler-Maruyama integration (dt = 1 day) of coupled inventory-price SDDE:
      dI/dt = k_in * (u(t - tau_ship) - 1) - lam_I * I(t)
      dP/dt = kappa * (P_eq - P(t)) - alpha_fb * max(0, P(t - tau_fb) - P_eq)
              + beta * max(0, -I(t)) + gamma_b * s_bdti(t) + sigma(t) * xi(t)
    Historical pre-start (t < 0) uses 2025 steady-state baseline: u=1, P=P_eq.
    """
    k_in, lam_I, kappa, beta, gamma_b, alpha_fb, p_eq = params
    T = len(u)
    I = np.zeros(T)
    P = np.zeros(T)
    I[0] = 0.0
    P[0] = p0
    sigma_arr = np.broadcast_to(np.asarray(noise_sigma, dtype=float), (T,))

    for t in range(T - 1):
        # Delayed Hormuz flow with optional AIS measurement jitter
        u_idx = t - tau_ship
        u_del = u[u_idx] if u_idx >= 0 else 1.0
        if ais_noise_std > 0.0 and rng is not None:
            u_del = max(0.0, u_del + rng.normal(0.0, ais_noise_std))

        # Delayed supply/demand response feedback with optional stochastic delay jitter
        if tau_fb_jitter_std > 0.0 and rng is not None and tau_fb > 0:
            eff_tau_fb = max(1, int(round(tau_fb + rng.normal(0.0, tau_fb_jitter_std))))
        else:
            eff_tau_fb = tau_fb

        p_idx = t - eff_tau_fb
        p_del = P[p_idx] if p_idx >= 0 else p_eq

        # Evaluate both increments using the old states, not the newly updated inventory.
        dI = k_in * (u_del - 1.0) - lam_I * I[t]
        dP_det = (
            kappa * (p_eq - P[t])
            - alpha_fb * max(0.0, p_del - p_eq)
            + beta * max(0.0, -I[t])
            + gamma_b * s_bdti[t]
        )
        sig_t = float(sigma_arr[t])
        stoch = (sig_t * rng.normal(0.0, 1.0)) if (sig_t > 0.0 and rng is not None) else 0.0
        I[t + 1] = I[t] + dI
        # Keep the existing numerical price floor, including stochastic runs.
        P[t + 1] = max(25.0, P[t] + dP_det + stoch)
    return I, P


def eval_metrics(y_true, y_pred):
    err = y_true - y_pred
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    r2 = float(1.0 - np.sum(err ** 2) / np.sum((y_true - np.mean(y_true)) ** 2))
    return rmse, mae, r2, err


def fit_model(u, s_bdti, p_obs, p_base, tau_ship: int, tau_fb: int):
    x0 = np.array([0.15, 0.12, 0.15, 6.0, 4.0, 0.15, p_base])
    lb = [0.005, 0.005, 0.005, 0.0, 0.0, 0.0, 55.0]
    ub = [0.5, 0.3, 0.5, 30.0, 20.0, 0.5, 80.0]
    # Fit against historical Dubai prices; these residuals are not held-out errors.
    res = least_squares(
        lambda p: simulate_dde(p, u, s_bdti, p_obs[0], tau_ship, tau_fb)[1] - p_obs,
        x0,
        bounds=(lb, ub),
        max_nfev=250,
    )
    I_sim, P_sim = simulate_dde(res.x, u, s_bdti, p_obs[0], tau_ship, tau_fb)
    rmse, mae, r2, err = eval_metrics(p_obs, P_sim)
    return res.x, I_sim, P_sim, rmse, mae, r2, err


# ---------------------------------------------------------------------------
# 3. Plotting Functions
# ---------------------------------------------------------------------------
def plot_fig1_overview(df, overlap, monthly_jk):
    fig, axes = plt.subplots(3, 1, figsize=(12.5, 9.2), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.0, 1.15]})
    crisis_start = pd.Timestamp("2026-02-28")

    # Panel A: Maritime Chokepoint Supply
    ax = axes[0]
    cap_7d = df["cap_mdwt"].rolling(7, min_periods=1).mean()
    ax.fill_between(df.index, 0, df["cap_mdwt"], color="#A0C4FF", alpha=0.35, label="PortWatch Daily Tanker Capacity (M DWT)")
    ax.plot(df.index, cap_7d, color=C_NAVY, lw=2.2, label="PortWatch 7-Day Rolling Mean (M DWT)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    hf_7d = df["hf_tanker"].rolling(7, min_periods=1).mean()
    ax2.plot(hf_7d.dropna().index, hf_7d.dropna(), color=C_TEAL, lw=1.8, ls="--", label="HiFleet 2026 Tankers/Day (7d Mean)")
    ax2.set_ylabel("HiFleet Tankers / Day", color=C_TEAL)
    ax2.tick_params(axis="y", colors=C_TEAL)
    ax2.set_ylim(0, 68)

    r_ov = overlap["hf_tanker"].corr(overlap["n_tanker"])
    ax.set_ylabel("Capacity (M DWT/day)")
    ax.set_ylim(0, 5.4)
    ax.set_title("A. Strait of Hormuz Tanker Capacity Collapse (PortWatch 2025–2026 & HiFleet 2026 Cross-Check)", loc="left")
    ax.axvline(crisis_start, color=C_RED, ls=":", lw=1.6)
    ax.axvspan(crisis_start, df.index[-1], color=C_RED, alpha=0.06)
    ax.annotate(
        f"Feb 28, 2026 Crisis Onset\n-95% drop: 48.2 -> 2.3 tankers/day\n2026 HiFleet vs PortWatch r = {r_ov:.3f}",
        xy=(crisis_start, 2.2),
        xytext=(pd.Timestamp("2026-04-12"), 3.65),
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=C_RED, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.3),
        fontsize=8.8,
    )
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper left", frameon=True, framealpha=0.94, fontsize=8.8)

    # Panel B: Asian Imports & Tanker Freight Rate
    ax = axes[1]
    jk_sub = monthly_jk.loc["2025-01-01":"2026-11-30"]
    ax.bar(jk_sub.index + pd.to_timedelta(6, unit="D"), jk_sub["Japan_kt"] / 1000.0, width=10, color="#2B6CB0", alpha=0.75, label="HiFleet ME -> Japan Crude (Mt/mo)")
    ax.bar(jk_sub.index + pd.to_timedelta(17, unit="D"), jk_sub["Korea_kt"] / 1000.0, width=10, color="#63B3ED", alpha=0.80, label="HiFleet ME -> South Korea Crude (Mt/mo)")
    ax.set_ylim(0, 14.8)
    ax.set_ylabel("Crude Imports (Mt/mo)")
    ax.set_title("B. Middle East -> Japan & Korea Crude Flows (HiFleet) vs. Dirty Tanker Freight Index (BDTI)", loc="left")
    ax.axvline(crisis_start, color=C_RED, ls=":", lw=1.6)
    ax.axvspan(crisis_start, df.index[-1], color=C_RED, alpha=0.06)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(df.index, df["BDTI"], color=C_ORANGE, lw=2.0, label="BDTI Crude Tanker Index (Right Axis)")
    ax2.set_ylabel("BDTI Index (pts)", color=C_ORANGE)
    ax2.tick_params(axis="y", colors=C_ORANGE)
    ax2.annotate(
        "BDTI Peak: 7,999 pts\n(Oct 13, 2026)",
        xy=(pd.Timestamp("2026-10-13"), 7999),
        xytext=(pd.Timestamp("2026-04-20"), 6800),
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C_ORANGE, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.2),
        fontsize=9,
    )
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper left", frameon=True, framealpha=0.9, ncol=2)

    # Panel C: Oil Benchmarks & Dubai-WTI Spread
    ax = axes[2]
    ax.plot(df.index, df["Dubai"], color=C_RED, lw=2.0, label="Dubai Futures (DCB=F — Asia/Japan Benchmark)")
    ax.plot(df.index, df["Brent"], color=C_NAVY, lw=1.6, alpha=0.88, label="Brent Spot (DCOILBRENTEU)")
    ax.plot(df.index, df["WTI"], color=C_SLATE, lw=1.5, ls="--", alpha=0.85, label="WTI Spot (DCOILWTICO — US Low-Hormuz Control)")
    ax.fill_between(df.index, df["WTI"], df["Dubai"], where=(df["Dubai"] > df["WTI"]), color=C_GOLD, alpha=0.20, label="Dubai - WTI Spread (Asia Premium)")
    ax.set_ylabel("Crude Price (USD/bbl)")
    ax.set_ylim(50, 158)
    ax.set_title("C. Crude Oil Benchmark Shock & Regional Asia Premium Blowout", loc="left")
    ax.axvline(crisis_start, color=C_RED, ls=":", lw=1.6)
    ax.axvspan(crisis_start, df.index[-1], color=C_RED, alpha=0.06)
    ax.annotate(
        "Dubai Peak: $137.82/bbl (Mar 19)\nDubai-WTI Spread: +$42.64 (Mar 23)",
        xy=(pd.Timestamp("2026-03-19"), 137.82),
        xytext=(pd.Timestamp("2026-05-05"), 141),
        bbox=dict(boxstyle="round,pad=0.32", fc="white", ec=C_RED, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2),
        fontsize=8.8,
    )
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, ncol=2, fontsize=8.8)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    fig.suptitle("Empirical Multi-Source Overview: Strait of Hormuz Chokepoint Disruption (2025–2026)", y=0.995)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_data_overview_2025_2026.png")
    plt.close(fig)


def plot_fig2_statistical_lag(df):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.2))

    # Panel A: Cross-Correlation Function on 7-day changes
    sub = df.loc["2025-01-15":"2026-12-06"].copy()
    cap7 = sub["cap_mdwt"].rolling(7).mean()
    d_cap = cap7.diff(7)
    lags = np.arange(0, 36)

    series_spec = [
        ("Dubai", "Dubai Futures (DCB=F)", C_RED, "-"),
        ("Brent", "Brent Spot", C_NAVY, "--"),
        ("WTI", "WTI Spot (Control)", C_SLATE, ":"),
        ("Dubai_WTI", "Dubai - WTI Spread", C_GOLD, "-."),
    ]
    n_eff = len(d_cap.dropna()) / 7.0  # approximate effective independent weekly obs
    ci_bound = 1.96 / np.sqrt(n_eff)

    ccf_summary = {}
    for col, label, color, ls in series_spec:
        d_tgt = sub[col].diff(7)
        vals = [float(d_cap.shift(k).corr(d_tgt)) for k in lags]
        ccf_summary[col] = {"lag0": round(vals[0], 4), "min_lag": int(lags[np.argmin(vals)]), "min_val": round(float(np.min(vals)), 4)}
        ax1.plot(lags, vals, color=color, ls=ls, lw=2.2, marker="o", markersize=3.5, label=label)

    ax1.axhline(0, color="black", lw=0.9)
    ax1.axhspan(-ci_bound, ci_bound, color="gray", alpha=0.15, label=f"Approx. 95% Band (±{ci_bound:.2f})")
    ax1.axvspan(18, 25, color=C_TEAL, alpha=0.10, label="Physical VLCC Voyage to JP/KR (18–25d)")
    ax1.annotate(
        f"Financial Shock Peak\nDubai: r={ccf_summary['Dubai']['min_val']:.3f} at lag={ccf_summary['Dubai']['min_lag']}d",
        xy=(ccf_summary["Dubai"]["min_lag"], ccf_summary["Dubai"]["min_val"]),
        xytext=(9, -0.34),
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C_RED),
        arrowprops=dict(arrowstyle="->", color=C_RED),
        fontsize=9,
    )
    ax1.set_xlabel("Shipping Lag $\\tau$ (Days after Hormuz Flow Change)")
    ax1.set_ylabel("Cross-Correlation $\\mathrm{Corr}(\\Delta_7 Q_{t-\\tau},\\, \\Delta_7 P_t)$")
    ax1.set_title("A. Empirical Lagged Correlation (Weekly Changes)", loc="left")
    ax1.set_xlim(0, 35)
    ax1.set_ylim(-0.42, 0.42)
    ax1.legend(loc="upper right", fontsize=8.3, frameon=True, framealpha=0.95)

    # Panel B: Regime Shift Scatter (Hormuz Flow vs Dubai Price colored by BDTI)
    pre = df.loc["2025-01-01":"2026-02-27"]
    cri = df.loc["2026-02-28":"2026-12-06"]
    sc = ax2.scatter(
        df["cap_mdwt"].rolling(7, min_periods=1).mean(),
        df["Dubai"],
        c=np.log10(df["BDTI"]),
        cmap="inferno_r",
        alpha=0.72,
        s=22,
        edgecolors="none",
    )
    cbar = fig.colorbar(sc, ax=ax2, pad=0.02)
    cbar.set_label(r"$\log_{10}(\mathrm{BDTI})$ Freight Stress")

    ax2.scatter(pre["cap_mdwt"].mean(), pre["Dubai"].mean(), s=130, color=C_TEAL, edgecolors="black", zorder=5, label=f"2025–Feb 26 Mean ({pre['cap_mdwt'].mean():.2f}M, ${pre['Dubai'].mean():.1f})")
    ax2.scatter(cri["cap_mdwt"].mean(), cri["Dubai"].mean(), s=130, color=C_RED, marker="D", edgecolors="black", zorder=5, label=f"Crisis Mean ({cri['cap_mdwt'].mean():.2f}M, ${cri['Dubai'].mean():.1f})")
    ax2.set_xlabel("Hormuz 7-Day Mean Tanker Capacity (M DWT/day)")
    ax2.set_ylabel("Dubai Futures Price (USD/bbl)")
    ax2.set_title("B. Nonlinear Regime Shift & Freight Dispersion", loc="left")
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.suptitle("Statistical Data Analysis: Lag Structure & Crisis Regime Hysteresis", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_statistical_lag_and_regimes.png")
    plt.close(fig)
    return ccf_summary


def plot_fig3_dde_vs_ode(df, u, s_bdti, p_obs, p_base):
    # Fit Memoryless ODE (tau_ship=0, tau_fb=0) vs Calibrated DDE (tau_ship=3, tau_fb_best)
    p_ode, I_ode, P_ode, rmse_ode, mae_ode, r2_ode, _ = fit_model(u, s_bdti, p_obs, p_base, tau_ship=0, tau_fb=0)

    # Fix shipping delay at three days; refit separately for each feedback delay.
    sweep = []
    for tau_fb in range(0, 36):
        params, I_sim, P_sim, rmse, mae, r2, err = fit_model(u, s_bdti, p_obs, p_base, tau_ship=3, tau_fb=tau_fb)
        sweep.append((tau_fb, rmse, mae, r2, params, I_sim, P_sim, err))

    best = min(sweep, key=lambda x: x[1])
    best_tau_fb, rmse_dde, mae_dde, r2_dde, p_dde, I_dde, P_dde, err_dde = best

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.5, 7.6), sharex=True, gridspec_kw={"height_ratios": [1.35, 0.85]})
    crisis_start = pd.Timestamp("2026-02-28")

    # Panel A: Real vs DDE vs No-Delay ODE
    ax1.plot(df.index, p_obs, color="black", lw=2.0, alpha=0.85, label="Observed Dubai Futures (DCB=F)")
    ax1.plot(
        df.index,
        P_ode,
        color=C_SLATE,
        lw=1.7,
        ls="--",
        label=f"Memoryless ODE ($\\tau_{{\\mathrm{{ship}}}}=0,\\, \\tau_{{\\mathrm{{fb}}}}=0$) | RMSE = {rmse_ode:.2f} USD, $R^2$ = {r2_ode:.3f}",
    )
    ax1.plot(
        df.index,
        P_dde,
        color=C_RED,
        lw=2.2,
        label=f"Coupled DDE ($\\tau_{{\\mathrm{{ship}}}}=3\\mathrm{{d}},\\, \\tau_{{\\mathrm{{fb}}}}={best_tau_fb}\\mathrm{{d}}$) | RMSE = {rmse_dde:.2f} USD, $R^2$ = {r2_dde:.3f}",
    )
    ax1.axvline(crisis_start, color=C_RED, ls=":", lw=1.4)
    ax1.axvspan(crisis_start, df.index[-1], color=C_RED, alpha=0.05)
    ax1.set_ylim(54, 152)
    ax1.set_ylabel("Dubai Crude Price (USD/bbl)")
    ax1.set_title("A. Coupled Delay Differential Equation (DDE) vs. Memoryless ODE Baseline", loc="left")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95)

    eq_box = (
        r"$\frac{dI}{dt} = k_{\mathrm{in}}(u(t-\tau_{\mathrm{ship}})-1) - \lambda_I I(t)$"
        + "\n"
        + r"$\frac{dP}{dt} = \kappa(P_{\mathrm{eq}}-P) - \alpha_{\mathrm{fb}}[P(t-\tau_{\mathrm{fb}})-P_{\mathrm{eq}}]_+ + \beta[-I]_+ + \gamma_B s_{\mathrm{BDTI}}$"
    )
    ax1.text(
        0.015,
        0.54,
        eq_box,
        transform=ax1.transAxes,
        fontsize=9.2,
        bbox=dict(boxstyle="round,pad=0.4", fc="#F7FAFC", ec="#CBD5E0", alpha=0.95),
    )

    # Panel B: Latent Inventory Anomaly I(t) & Delayed Cooling Pressure
    ax2.axhline(0, color="black", lw=0.9)
    ax2.fill_between(df.index, 0, I_dde, where=(I_dde < 0), color=C_ORANGE, alpha=0.35, label="Regional Inventory Deficit ($I(t) < 0$)")
    ax2.fill_between(df.index, 0, I_dde, where=(I_dde >= 0), color=C_TEAL, alpha=0.30, label="Regional Buffer Surplus ($I(t) \\geq 0$)")
    ax2.plot(df.index, I_dde, color=C_NAVY, lw=1.8, label="Simulated Buffer State $I(t)$")
    ax2.axvline(crisis_start, color=C_RED, ls=":", lw=1.4)
    ax2.set_ylabel("Normalized Buffer $I(t)$")
    ax2.set_title("B. Underlying Physical Supply Buffer State Driving Price Deficit Pressure", loc="left")
    ax2.legend(loc="lower left", frameon=True, ncol=3, fontsize=9)
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    fig.suptitle("Differential Equation Modeling: Capturing Overshoot & Delayed Pullback via DDE", y=0.995)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_dde_vs_nodelay_ode.png")
    plt.close(fig)
    return {
        "ode_rmse": rmse_ode,
        "ode_mae": mae_ode,
        "ode_r2": r2_ode,
        "ode_params": [float(x) for x in p_ode],
        "best_tau_fb": int(best_tau_fb),
        "dde_rmse": rmse_dde,
        "dde_mae": mae_dde,
        "dde_r2": r2_dde,
        "dde_params": [float(x) for x in p_dde],
        "sweep": [(int(s[0]), float(s[1]), float(s[3])) for s in sweep],
        "err_dde": err_dde,
        "P_dde": P_dde,
        "p_dde_arr": p_dde,
    }


def plot_fig4_montecarlo(df, u, s_bdti, p_obs, best_tau_fb, p_dde, err_dde, P_dde):
    # Calibrate discrete-step OU diffusion sigma_W = sigma_resid(regime) * sqrt(1 - (1 - kappa)^2)
    crisis_mask = df.index >= pd.Timestamp("2026-02-28")
    kappa_eff = float(p_dde[2])
    ou_factor = np.sqrt(max(1e-4, 1.0 - (1.0 - kappa_eff) ** 2))
    sig_pre = float(np.std(err_dde[~crisis_mask])) * ou_factor
    sig_cri = float(np.std(err_dde[crisis_mask])) * ou_factor
    sigma_schedule = np.where(crisis_mask, sig_cri, sig_pre)

    # A fixed seed makes the random draws repeatable with the same environment.
    rng = np.random.default_rng(202612)
    N_mc = 500
    T = len(u)
    mc_paths = np.zeros((N_mc, T))

    for i in range(N_mc):
        _, P_mc = simulate_dde(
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
        mc_paths[i, :] = P_mc

    mc_mean = mc_paths.mean(axis=0)
    # Quantiles are across simulated paths separately for each calendar day.
    q025, q25, q75, q975 = np.percentile(mc_paths, [2.5, 25, 75, 97.5], axis=0)
    coverage_95 = float(np.mean((p_obs >= q025) & (p_obs <= q975)) * 100.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.55, 1.0]})
    crisis_start = pd.Timestamp("2026-02-28")

    # Panel A: MC Ensemble
    for j in range(15):
        ax1.plot(df.index, mc_paths[j], color="#90CDF4", lw=0.65, alpha=0.45)
    ax1.fill_between(df.index, q025, q975, color=C_BLUE, alpha=0.18, label=f"95% Monte Carlo Envelope (Coverage = {coverage_95:.1f}%)")
    ax1.fill_between(df.index, q25, q75, color=C_BLUE, alpha=0.33, label="50% Interquartile Band")
    ax1.plot(df.index, mc_mean, color=C_NAVY, lw=1.9, label=f"Stochastic DDE Mean ($N={N_mc}$ runs)")
    ax1.plot(df.index, p_obs, color=C_RED, lw=1.7, label="Observed Dubai Futures (DCB=F)")
    ax1.axvline(crisis_start, color=C_RED, ls=":", lw=1.3)
    ax1.set_ylim(48, 152)
    ax1.set_ylabel("Dubai Crude Price (USD/bbl)")
    ax1.set_title("A. Stochastic DDE Monte Carlo Ensemble ($\\sigma_{W}(t)$ + $\\tau_{\\mathrm{fb}}\\sim\\mathcal{N}(21,3^2)$ + AIS Noise)", loc="left")
    ax1.legend(loc="upper left", fontsize=8.4, frameon=True, framealpha=0.95)
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    # Panel B: Residual Error Histogram
    mu_e = float(np.mean(err_dde))
    std_e = float(np.std(err_dde))
    ax2.hist(err_dde, bins=32, density=True, color=C_TEAL, alpha=0.65, edgecolor="white", label="DDE Residual $e_t = P_{\\mathrm{obs}} - P_{\\mathrm{DDE}}$")
    xs = np.linspace(err_dde.min(), err_dde.max(), 200)
    ax2.plot(xs, norm.pdf(xs, mu_e, std_e), color=C_RED, lw=2.2, label=f"Gaussian Fit $\\mathcal{{N}}({mu_e:.2f},\\, {std_e:.2f}^2)$")
    ax2.axvline(0, color="black", ls="--", lw=1.0)
    ax2.set_ylim(0, 0.095)
    ax2.set_xlabel("Prediction Residual (USD/bbl)")
    ax2.set_ylabel("Probability Density")
    ax2.set_title("B. Model Error Distribution & Normality Check", loc="left")
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.95)

    fig.suptitle("Randomness & Stochasticity: Monte Carlo Robustness and Error Distribution", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_stochastic_montecarlo_diagnostics.png")
    plt.close(fig)
    return {
        "n_mc": N_mc,
        "sigma_pre_ou": sig_pre,
        "sigma_crisis_ou": sig_cri,
        "coverage_95_pct": coverage_95,
        "resid_mean": mu_e,
        "resid_std": std_e,
    }


def plot_fig5_sensitivity(u, s_bdti, p_obs, sweep, best_tau_fb, p_dde):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0))

    # Panel A: Delay Sweep (tau_fb = 0..35)
    taus = [s[0] for s in sweep]
    rmses = [s[1] for s in sweep]
    r2s = [s[2] for s in sweep]
    ax1.plot(taus, rmses, color=C_NAVY, lw=2.2, marker="o", markersize=4, label="DDE RMSE (USD/bbl)")
    ax1.axvline(best_tau_fb, color=C_RED, ls="--", lw=1.5, label=f"Optimal $\\tau_{{\\mathrm{{fb}}}}^* = {best_tau_fb}$d (Min RMSE = {min(rmses):.2f} USD)")
    ax1.axvspan(18, 25, color=C_TEAL, alpha=0.12, label="VLCC Asia Round-Trip Window (18–25d)")
    ax1.scatter([0], [rmses[0]], color=C_SLATE, s=85, zorder=5, label=f"No-Feedback-Delay ODE ($\\tau_{{\\mathrm{{fb}}}}=0$): {rmses[0]:.2f} USD")
    ax1.set_ylim(10.14, 10.92)
    ax1.set_xlabel("Market/Supply Adjustment Feedback Delay $\\tau_{\\mathrm{fb}}$ (Days)")
    ax1.set_ylabel("Calibration RMSE (USD/bbl)")
    ax1.set_title("A. Feedback Delay Sweep Identifying 21-Day Optimal Lag", loc="left")
    ax1.legend(loc="upper right", fontsize=8.3, frameon=True, framealpha=0.95)

    # Panel B: +/- 25% One-at-a-Time Parameter Sensitivity Tornado
    names = [
        ("k_in", "$k_{\\mathrm{in}}$ (Hormuz Inflow Gain)"),
        ("lam_I", "$\\lambda_I$ (Inventory Damping)"),
        ("kappa", "$\\kappa$ (Mean Reversion Speed)"),
        ("beta", "$\\beta$ (Inventory Shortage Elasticity)"),
        ("gamma_b", "$\\gamma_B$ (BDTI Freight Shock)"),
        ("alpha_fb", "$\\alpha_{\\mathrm{fb}}$ (Delayed Feedback)"),
        ("p_eq", "$P_{\\mathrm{eq}}$ (Equilibrium Price)"),
    ]
    _, _, _, base_rmse, _, _ = (None, None, None, *eval_metrics(p_obs, simulate_dde(p_dde, u, s_bdti, p_obs[0], 3, best_tau_fb)[1])[:3])

    # Change one fitted parameter at a time without refitting the others.
    sens_records = []
    for idx_p, (_, label) in enumerate(names):
        p_minus = p_dde.copy()
        p_plus = p_dde.copy()
        p_minus[idx_p] *= 0.75
        p_plus[idx_p] *= 1.25
        rmse_minus = eval_metrics(p_obs, simulate_dde(p_minus, u, s_bdti, p_obs[0], 3, best_tau_fb)[1])[0]
        rmse_plus = eval_metrics(p_obs, simulate_dde(p_plus, u, s_bdti, p_obs[0], 3, best_tau_fb)[1])[0]
        delta_minus = rmse_minus - base_rmse
        delta_plus = rmse_plus - base_rmse
        max_impact = max(abs(delta_minus), abs(delta_plus))
        sens_records.append((label, delta_minus, delta_plus, max_impact))

    sens_records.sort(key=lambda r: r[3])  # ascending so top impact is at top of barh
    y_pos = np.arange(len(sens_records))
    ax2.barh(y_pos - 0.17, [r[1] for r in sens_records], height=0.32, color=C_BLUE, alpha=0.85, label="-25% Perturbation")
    ax2.barh(y_pos + 0.17, [r[2] for r in sens_records], height=0.32, color=C_ORANGE, alpha=0.85, label="+25% Perturbation")
    ax2.axvline(0, color="black", lw=1.0)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([r[0] for r in sens_records])
    ax2.set_xlabel("Change in Model RMSE vs. Calibrated Baseline (USD/bbl)")
    ax2.set_title("B. One-at-a-Time Parameter Sensitivity ($\\pm 25\\%$)", loc="left")
    ax2.legend(loc="lower right", fontsize=8.5, frameon=True)

    fig.suptitle("Model Validation: Delay Parameter Identification & Sensitivity Analysis", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_delay_sweep_and_sensitivity.png")
    plt.close(fig)
    return [(r[0], round(r[1], 3), round(r[2], 3)) for r in reversed(sens_records)]


def main():
    df, overlap, monthly_jk = load_aligned_data()
    u, s_bdti, p_obs, cap_base, bdti_base, p_base = build_inputs(df)

    plot_fig1_overview(df, overlap, monthly_jk)
    ccf_summary = plot_fig2_statistical_lag(df)
    dde_res = plot_fig3_dde_vs_ode(df, u, s_bdti, p_obs, p_base)
    mc_res = plot_fig4_montecarlo(
        df, u, s_bdti, p_obs, dde_res["best_tau_fb"], dde_res["p_dde_arr"], dde_res["err_dde"], dde_res["P_dde"]
    )
    sens_res = plot_fig5_sensitivity(u, s_bdti, p_obs, dde_res["sweep"], dde_res["best_tau_fb"], dde_res["p_dde_arr"])

    summary = {
        "dataset_days": int(len(df)),
        "date_range": [df.index[0].strftime("%Y-%m-%d"), df.index[-1].strftime("%Y-%m-%d")],
        "hifleet_portwatch_overlap_days": int(len(overlap)),
        "hifleet_portwatch_corr": round(float(overlap["hf_tanker"].corr(overlap["n_tanker"])), 4),
        "hifleet_outbound_share": round(float(overlap["hf_outbound"].sum() / overlap["hf_tanker"].sum()), 4),
        "ccf_summary": ccf_summary,
        "ode_baseline": {"rmse": round(dde_res["ode_rmse"], 3), "mae": round(dde_res["ode_mae"], 3), "r2": round(dde_res["ode_r2"], 4), "params": np.round(dde_res["ode_params"], 4).tolist()},
        "dde_best": {"tau_ship": 3, "tau_fb": dde_res["best_tau_fb"], "rmse": round(dde_res["dde_rmse"], 3), "mae": round(dde_res["dde_mae"], 3), "r2": round(dde_res["dde_r2"], 4), "params": np.round(dde_res["dde_params"], 4).tolist()},
        "montecarlo": {k: round(v, 4) if isinstance(v, float) else v for k, v in mc_res.items()},
        "sensitivity_ranked": sens_res,
    }
    (OUT_DIR / "model_metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
