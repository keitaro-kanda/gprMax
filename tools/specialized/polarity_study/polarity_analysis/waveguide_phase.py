#!/usr/bin/env python3
"""
waveguide_phase.py  --  エコーの位相と、導波路モデルによる予想の比較（考察：導波路の検証 (a)）
==============================================================================================

幅の狭い岩塊が誘電体の平板導波路として働き、底面エコーの位相を高さに比例して進める、という説明を
シミュレーションの A-scan で確かめる。analyze_polarity.py の出力（traces.npz、polarity_results.csv、
analysis_settings.json）だけを読む。

    python waveguide_phase.py

実行すると、解析フォルダだけを尋ねる（既定は analyze_polarity.py の CAMPAIGN_DIR / analysis / ANALYSIS_NAME）。
ほかの設定は冒頭の定数で決める。

1. 位相回転テスト
   送信波形の位相を一様に phi だけ回した波形  s(t) cos(phi) - H[s](t) sin(phi)  （H はヒルベルト変換）を、
   論文と同じ方法（polarity_core.ncc_face）で判定する。phi が 90° を超えると Type 2 になることを示す。

2. エコーの位相 phi の推定（全てのケース・面）
   時間窓 tau ± T_w で、エコー x(t) と送信波形 s(t) の解析信号の相関をとる。相関の絶対値が最大になる t'
   （|t' - tau| <= SEARCH_NS）で包絡線を合わせ、そこでの相関の偏角を phi とする。期待される極性を 0° とする
   （期待される極性が P-N-P なら 180° ずらす）。t' - tau を包絡線の遅れとして記録する。

3. 位相と高さの関係（深さ DEPTH_M のケース）
   対象・面・幅ごとに、高さ方向に折り返しを戻した phi を高さに対して直線で当てはめ、傾き（°/m）と
   その標準誤差、直線からのずれの RMS を求める。ずれには高さに対する曲がりのような系統的なものも含まれるので、
   標準誤差は不確かさを小さめに表すことがある。
   上面と底面のエコーが重なるケース（type_reason = overlap）は使わない。

導波路モデル（岩塊の底面だけ）
   誘電体の平板（比誘電率 eps_t、幅 w）を比誘電率 eps_b の媒質が囲む導波路の基本モード（電場が側面に平行、TE0）。
   伝搬定数 beta は  k_x tan(k_x w / 2) = gamma、 k_x^2 = k_t^2 - beta^2、 gamma^2 = beta^2 - k_b^2  から求める。
   位相の進み  dphi = 2 h (k_t - beta)（往復）、傾きは 2 (k_t - beta)。群遅延は 2 h (d beta/d omega - 1/v_t)。
   周波数はスペクトルのピーク（analysis_settings.json）、誘電率は analysis_settings.json の値。
   比誘電率が周囲より低い空洞は導波路にならないので、モデルの値は空欄にする。
フレネル帯の位相（全ての面）
   幅 w の帯状の反射面（2D）の、無限平面に対する反射の位相。フレネル積分から求め、符号は phi に合わせる。
   予想 = フレネル帯の位相 + dphi が 90〜270°（+360° の倍数）なら Type 2 と予想する。

出力（<解析フォルダ>/waveguide_phase/）
  phase_estimates.csv       ケース・面ごとの phi、包絡線の遅れ、フレネル帯の位相、導波路の位相と群遅延、予想した Type
  phase_slope.csv           深さ DEPTH_M の、対象・面・幅ごとの位相の傾き（観測と標準誤差、直線からのずれの RMS、モデル）
  phase_summary.json        設定、位相回転テストの境界、予想した Type の一致数、傾きの相関
  phase_rotation_test.png/.pdf   左：位相を回した送信波形、右：判定した rho と phi
  rock_bottom_phase.png/.pdf     岩塊の底面：高さに対する位相（幅 PANEL_WIDTHS_M ごと）と予想
  void_bottom_phase.png/.pdf     空洞の底面：高さに対する位相（参考。予想はフレネル帯の位相だけ）
  top_phase_fresnel.png/.pdf     上面：w / 2r_F に対する位相とフレネル帯の位相（参考）
  phase_slope.png/.pdf           岩塊の底面：幅に対する傾き（エラーバーは直線の当てはめの標準誤差）。
                                 左：幅 NARROW_MAX_W_M 以下、右：全ての幅
  type_map_predicted.png/.pdf    岩塊の底面：深さ TYPE_MAP_DEPTHS_M ごとの Type（点の色）と、予想が Type 2 になる範囲
                                 （blue の網掛け、境界は黒線）。予想と合わないケースは白抜き（枠は Type の色）。凡例は図の右の外。
                                 境界線は予想の位相 90° から 180° ごと。図の上に 90° と 270° の値を書く

図にはグリッド線と補助目盛りを描く（figure_style.py）。
"""
from __future__ import annotations

import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import polarity_core as pc                    # noqa: E402
from ask_input import ask_path                # noqa: E402
from echo_overlap_test import load_inputs     # noqa: E402

try:
    from analyze_polarity import CAMPAIGN_DIR, ANALYSIS_NAME
except Exception:                      # pragma: no cover
    CAMPAIGN_DIR, ANALYSIS_NAME = Path("."), "ncc_v02"

import figure_style  # noqa: E402
figure_style.apply()
import matplotlib.pyplot as plt        # noqa: E402
from scipy.optimize import brentq      # noqa: E402
from scipy.signal import hilbert       # noqa: E402
from scipy.special import fresnel      # noqa: E402

VERSION = "1.1.3"
# =============================================================================
# 設定
# =============================================================================
SEARCH_NS = 1.0                    # 包絡線を合わせる t' を探す範囲 |t' - tau| [ns]
DEPTH_M = 2.0                      # 位相と高さの関係を見る深さ [m]
NARROW_MAX_W_M = 1.2               # 傾きの図の左パネルに入れる幅の上限 [m]（これより広いと角からの成分が混ざる）
PANEL_WIDTHS_M = {"rock": [0.2, 0.4, 0.8, 1.2], "void": [0.6, 1.2, 1.8, 2.4]}   # 位相と高さの図のパネル
TYPE_MAP_DEPTHS_M = [1.0, 2.0, 4.0]   # Type と予想の図のパネル（深さ）
TYPE_MAP_W_MIN_M = 0.15               # 予想の範囲を描く幅の下限 [m]（計算した最小の幅 0.2 m の少し下）
PHASE_LABELS_DEG = [90, 270]          # Type と予想の図で値を書く境界線の位相 [°]。450° 以上は線の間隔が狭いので書かない
ROTATION_EXAMPLES = [0, 45, 90, 135, 180]   # 位相回転テストの波形の例 [°]
FORMATS = ["png", "pdf"]
C0 = 299792458.0
PAD = 2000                         # 送信波形のヒルベルト変換のためのゼロ詰め（標本数）
TYPE_COLOR = {1: "r", 2: "b", 3: "0.5"}
ROTATION_COLORS = ["k", "tab:orange", "tab:green", "tab:purple", "tab:blue"]


# =============================================================================
# 計算
# =============================================================================
def padded_template(tpl):
    """主ピークを PAD + peak_index に置いたゼロ詰めの s(t) と、その解析信号"""
    sp = np.zeros(tpl.s.size + 2 * PAD)
    sp[PAD:PAD + tpl.s.size] = tpl.s
    return sp, hilbert(sp)


def rotation_test(tpl, t_w_s, lag_max_s):
    sp, sa = padded_template(tpl)
    sh = np.imag(sa)
    tau = (PAD + tpl.peak_index) * tpl.dt
    phis = np.arange(0, 181, 1)
    rho = np.array([pc.ncc_face(np.cos(np.radians(p)) * sp - np.sin(np.radians(p)) * sh,
                                tpl.dt, tpl, tau, t_w_s, lag_max_s).rho_best for p in phis])
    t_ns = (np.arange(sp.size) - (PAD + tpl.peak_index)) * tpl.dt * 1e9
    return phis, rho, t_ns, sp, sh


def echo_phase(x, tau_s, tpl, sa, t_w_s):
    """(phi [°], 包絡線の遅れ t' - tau [ns])。期待される極性による補正はしない"""
    dt = tpl.dt
    xa = hilbert(np.asarray(x, float))
    i0 = int(round(tau_s / dt))
    w = int(round(t_w_s / dt))
    m = int(round(SEARCH_NS * 1e-9 / dt))
    idx = np.arange(i0 - w, i0 + w + 1)
    best_v, best_c = 0j, 0
    for c in range(-m, m + 1):
        j = idx - (i0 + c) + PAD + tpl.peak_index
        ok = (j >= 0) & (j < sa.size) & (idx >= 0) & (idx < xa.size)
        v = np.sum(xa[idx[ok]] * np.conj(sa[j[ok]]))
        if abs(v) > abs(best_v):
            best_v, best_c = v, c
    return float(np.degrees(np.angle(best_v))), best_c * dt * 1e9


def wrap180(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def fresnel_strip_phase(w, r_f):
    """幅 w の帯状反射面（2D）の、無限平面に対する反射の位相 [°]（phi と同じ符号）"""
    z = math.sqrt(2.0) * (w / 2.0) / r_f
    s, c = fresnel(z)
    return -float(np.degrees(np.angle((c + 1j * s) / (0.5 + 0.5j))))


def slab_beta(w, f, eps_t, eps_b):
    """誘電体平板の基本モード（TE0）の (k_t, beta)。eps_t <= eps_b なら None"""
    if eps_t <= eps_b:
        return None
    k0 = 2 * math.pi * f / C0
    kt, kb = k0 * math.sqrt(eps_t), k0 * math.sqrt(eps_b)
    v = (w / 2) * math.sqrt(kt ** 2 - kb ** 2)
    u = brentq(lambda u: u * math.tan(u) - math.sqrt(max(v ** 2 - u ** 2, 0.0)), 1e-12,
               min(v, math.pi / 2 - 1e-9))
    return kt, math.sqrt(kt ** 2 - (u / (w / 2)) ** 2)


def slab_phase_and_delay(w, h, f, eps_t, eps_b, df=5e6):
    """導波路の位相の進み [°] と群遅延 [ns]（往復）。導波路にならなければ (nan, nan)"""
    r = slab_beta(w, f, eps_t, eps_b)
    if r is None:
        return math.nan, math.nan
    kt, beta = r
    b1 = slab_beta(w, f - df, eps_t, eps_b)[1]
    b2 = slab_beta(w, f + df, eps_t, eps_b)[1]
    inv_vg = (b2 - b1) / (2 * math.pi * 2 * df)
    return math.degrees(2 * h * (kt - beta)), 2 * h * (inv_vg - math.sqrt(eps_t) / C0) * 1e9


def unwrap_deg(a):
    u = np.degrees(np.unwrap(np.radians(a)))
    return u + 360.0 if u.size and u[0] < -90 else u


# =============================================================================
# 図
# =============================================================================
def save(fig, base: Path):
    base.parent.mkdir(parents=True, exist_ok=True)
    for ext in FORMATS:
        fig.savefig(base.with_suffix("." + ext), dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_rotation(phis, rho, t_ns, sp, sh, out: Path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.2))
    for ph, col in zip(ROTATION_EXAMPLES, ROTATION_COLORS):
        y = np.cos(np.radians(ph)) * sp - np.sin(np.radians(ph)) * sh
        a1.plot(t_ns, y, color=col, lw=1.6, label=f"{ph}°")
    a1.set_xlim(-2, 2.5)
    a1.set_xlabel("t (ns)")
    a1.set_ylabel("Normalized amplitude")
    a1.set_title("Phase-rotated s(t)")
    a1.legend(loc="upper right", frameon=False)
    a2.plot(phis, rho, color="k", lw=2)
    a2.axhline(0.5, color="r", ls="--", lw=1.2)
    a2.axhline(-0.5, color="b", ls="--", lw=1.2)
    a2.axvline(90, color="0.4", ls=":", lw=1.2)
    a2.text(20, 0.6, "Type 1", color="r")
    a2.text(130, -0.45, "Type 2", color="b")
    a2.set_xlim(0, 180)
    a2.set_ylim(-1.05, 1.05)
    a2.set_xticks(range(0, 181, 30))
    a2.set_xlabel("Phase rotation φ (°)")
    a2.set_ylabel(r"$\rho$")
    a2.set_title(r"Judged $\rho$")
    fig.tight_layout()
    save(fig, out)


def plot_phase_vs_height(rows, target, widths, model_fn, out: Path):
    """高さに対する底面の位相（観測は高さ方向に折り返しを戻した値）。model_fn(w, h, r_f) が予想の位相"""
    fig, axes = plt.subplots(1, len(widths), figsize=(4.5 * len(widths), 5.6), sharey=True, squeeze=False)
    axes = axes[0]
    ymax = 90.0
    for ax, w in zip(axes, widths):
        q = sorted([r for r in rows if r["target"] == target and r["face"] == "bottom"
                    and r["width_m"] is not None and np.isclose(r["depth_m"], DEPTH_M) and np.isclose(r["width_m"], w)
                    and r["type_reason"] != pc.REASON_OVERLAP], key=lambda r: r["height_m"])
        if not q:
            continue
        h = np.array([r["height_m"] for r in q])
        obs = unwrap_deg(np.array([r["phi_deg"] for r in q]))
        hh = np.linspace(h.min(), h.max(), 120)
        rf = np.interp(hh, h, [r["fresnel_radius_m"] for r in q])
        mod = np.array([model_fn(w, x, r) for x, r in zip(hh, rf)])
        ymax = max(ymax, np.nanmax(obs), np.nanmax(mod))
        ax.plot(hh, mod, color="k", lw=2, label="Model")
        for t in (1, 2, 3):
            m = np.array([r["type"] == t for r in q])
            if m.any():
                ax.scatter(h[m], obs[m], s=60, color=TYPE_COLOR[t], edgecolors="k", zorder=3, label=f"Type {t}")
        ax.set_title(f"w = {w:g} m")
        ax.set_xlabel("Height h (m)")
    top = 90.0 * math.ceil((ymax + 30) / 90.0)
    for ax in axes:
        for lo in range(90, int(top), 360):
            ax.axhspan(lo, lo + 180, color="tab:blue", alpha=0.12, lw=0, zorder=0)
    axes[0].set_ylim(-60, top)
    axes[0].set_yticks(range(0, int(top) + 1, 90))
    axes[0].set_ylabel("Phase φ (°)")
    axes[0].legend(loc="upper left", frameon=False)
    fig.tight_layout()
    save(fig, out)


def plot_top(rows, out: Path):
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for tg, col, mk in (("rock", "dimgray", "s"), ("void", "tab:blue", "o")):
        q = [r for r in rows if r["face"] == "top" and r["target"] == tg and r["group"] != "slab"]
        ax.scatter([r["width_over_fresnel_diameter"] for r in q], [r["phi_deg"] for r in q],
                   s=22, color=col, marker=mk, alpha=0.6, label="Boulder" if tg == "rock" else tg.capitalize())
    xx = np.linspace(0.05, max(r["width_over_fresnel_diameter"] or 0 for r in rows), 300)
    ax.plot(xx, [fresnel_strip_phase(2 * x, 1.0) for x in xx], color="k", lw=2, label="2D Fresnel strip")
    ax.axhline(90, color="b", ls="--", lw=1.2)
    ax.set_xlabel(r"$w / 2r_{\rm F}$")
    ax.set_ylabel("Phase φ (°)")
    ax.set_title("Top echo phase")
    ax.set_ylim(-60, 100)
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    save(fig, out)


def plot_slope(slopes, out: Path):
    q = sorted([s for s in slopes if s["target"] == "rock" and s["face"] == "bottom"], key=lambda s: s["width_m"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    for ax, sel, title in ((axes[0], [s for s in q if s["width_m"] <= NARROW_MAX_W_M + 1e-9],
                            f"w ≤ {NARROW_MAX_W_M:g} m"), (axes[1], q, "All widths")):
        w = [s["width_m"] for s in sel]
        ax.errorbar(w, [s["slope_obs_deg_per_m"] for s in sel], yerr=[s["slope_se_deg_per_m"] for s in sel],
                    fmt="o-", color="k", lw=1.6, ms=7, capsize=4, label="Simulation")
        ax.plot(w, [s["slope_model_deg_per_m"] for s in sel], "s--", color="r", lw=1.6, ms=6, label="Waveguide model")
        ax.set_xlabel("Width w (m)")
        ax.set_title(title)
        ax.legend(loc="upper right", frameon=False)
    axes[0].set_ylabel("dφ/dh (°/m)")
    fig.tight_layout()
    save(fig, out)


def plot_type_map(rows, model_fn, rf_fn, out: Path):
    """岩塊の底面：深さごとに、Type（点の色）と予想が Type 2 になる範囲（網掛け、境界は黒線）"""
    q = [r for r in rows if r["target"] == "rock" and r["face"] == "bottom" and r["group"] != "slab"
         and r["width_m"] is not None]
    wmax = max(r["width_m"] for r in q) * 1.05
    hmax = max(r["height_m"] for r in q) * 1.05
    ww = np.linspace(TYPE_MAP_W_MIN_M, wmax, 160)
    hh = np.linspace(0.05, hmax, 120)
    fig, axes = plt.subplots(1, len(TYPE_MAP_DEPTHS_M), figsize=(5.6 * len(TYPE_MAP_DEPTHS_M), 5.6),
                             sharey=True, squeeze=False)
    axes = axes[0]
    for ax, dep in zip(axes, TYPE_MAP_DEPTHS_M):
        phase = np.array([[model_fn(w_, h_, rf_fn(dep, h_)) for w_ in ww] for h_ in hh])
        ax.contourf(ww, hh, np.cos(np.radians(phase)), levels=[-1.5, 0.0], colors=["tab:blue"], alpha=0.18)
        ax.contour(ww, hh, phase, levels=np.arange(90, max(phase.max(), 91), 180), colors="k", linewidths=1.4)
        for v in PHASE_LABELS_DEG:      # 境界線が図の上端に出る位置の、枠の上に位相の値を書く
            w_top = ww[int(np.argmax(phase[-1] < v))]
            ax.annotate(f"{v:g}°", (w_top, hmax), xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", annotation_clip=False)
        g = [r for r in q if np.isclose(r["depth_m"], dep)]
        is_bad = lambda r: r["predicted_type"] != "" and r["type"] in (1, 2) and r["predicted_type"] != r["type"]
        for t in (1, 2, 3):
            s = [r for r in g if r["type"] == t and not is_bad(r)]
            if s:
                ax.scatter([r["width_m"] for r in s], [r["height_m"] for r in s], s=70, marker="s",
                           color=TYPE_COLOR[t], edgecolors="none", zorder=3)
            b = [r for r in g if r["type"] == t and is_bad(r)]
            if b:   # 予想と合わないケースは白抜き（枠は Type の色）
                ax.scatter([r["width_m"] for r in b], [r["height_m"] for r in b], s=70, marker="s",
                           facecolors="white", edgecolors=TYPE_COLOR[t], linewidths=2.0, zorder=4)
        ax.set_xlim(0, wmax)
        ax.set_ylim(0, hmax)
        ax.set_title(f"d = {dep:g} m")
        ax.set_xlabel("Width w (m)")
    axes[0].set_ylabel("Height h (m)")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], ls="none", marker="s", ms=9, color=TYPE_COLOR[t], label=f"Type {t}") for t in (1, 2, 3)]
    handles += [Line2D([], [], ls="none", marker="s", ms=9, mfc="white", mec="0.3", mew=2.0, label="Mismatch"),
                Patch(facecolor="tab:blue", alpha=0.18, edgecolor="k", label="Predicted Type 2")]
    axes[-1].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
    fig.tight_layout()
    save(fig, out)


# =============================================================================
# main
# =============================================================================
def load_rows(p_csv: Path):
    with open(p_csv, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("depth_m", "height_m", "width_m", "tau_ns", "fresnel_radius_m", "width_over_fresnel_diameter"):
            r[k] = float(r[k]) if r.get(k, "") not in ("", None) else None
        r["type"] = int(r["type"])
    return rows


def main():
    adir = ask_path("解析フォルダ", CAMPAIGN_DIR / "analysis" / ANALYSIS_NAME)
    tpl, t_w_s, lag_max_s, rho_min, settings = load_inputs(adir)
    out = adir / "waveguide_phase"
    out.mkdir(parents=True, exist_ok=True)
    fc = settings["fresnel_constants"]
    eps_b = float(fc["eps_background"])
    eps_t = {k: float(v) for k, v in fc["eps_target"].items()}
    f_pk = float(settings["transmitted_waveform"]["spectrum"]["peak_hz"])
    print(f"analysis : {adir}")
    print(f"settings : f = {f_pk*1e-6:.0f} MHz, eps_b = {eps_b:g}, eps_t = {eps_t}, T_w = {t_w_s*1e9:g} ns, "
          f"search |t' - tau| <= {SEARCH_NS:g} ns")

    # 1. 位相回転テスト
    phis, rho, t_ns, sp, sh = rotation_test(tpl, t_w_s, lag_max_s)
    phi_flip = int(phis[rho < 0].min()) if (rho < 0).any() else None
    print(f"rotation : rho < 0 from phi = {phi_flip}°; rho just before/after = {rho[phi_flip-1]:+.3f} / "
          f"{rho[phi_flip]:+.3f}")
    plot_rotation(phis, rho, t_ns, sp, sh, out / "phase_rotation_test")

    # 2. エコーの位相
    _, sa = padded_template(tpl)
    z = np.load(adir / "traces.npz")
    ids = {str(c): k for k, c in enumerate(z["case_ids"])}
    xs = z["x"]
    rows = load_rows(adir / "polarity_results.csv")
    for r in rows:
        r["phi_deg"] = r["envelope_delay_ns"] = r["fresnel_phase_deg"] = math.nan
        r["waveguide_phase_deg"] = r["waveguide_delay_ns"] = r["predicted_phase_deg"] = math.nan
        r["predicted_type"] = ""
        if r["case_id"] not in ids or r["type_reason"] == pc.REASON_OVERLAP:
            continue
        ph, tg = echo_phase(xs[ids[r["case_id"]]], r["tau_ns"] * 1e-9, tpl, sa, t_w_s)
        if r["expected_polarity"] != tpl.polarity:
            ph += 180.0
        r["phi_deg"] = float(wrap180(ph))
        r["envelope_delay_ns"] = tg
        if r["width_m"] is None:                      # 平行平板
            continue
        r["fresnel_phase_deg"] = fresnel_strip_phase(r["width_m"], r["fresnel_radius_m"])
        pred = r["fresnel_phase_deg"]
        if r["face"] == "bottom":
            wg, gd = slab_phase_and_delay(r["width_m"], r["height_m"], f_pk, eps_t[r["target"]], eps_b)
            r["waveguide_phase_deg"], r["waveguide_delay_ns"] = wg, gd
            if np.isfinite(wg):
                pred += wg
        r["predicted_phase_deg"] = pred
        if r["target"] == "rock" or r["face"] == "top":
            r["predicted_type"] = 2 if math.cos(math.radians(pred)) < 0 else 1

    fields = ["case_id", "group", "target", "face", "depth_m", "height_m", "width_m", "expected_polarity",
              "type", "type_reason", "phi_deg", "envelope_delay_ns", "fresnel_phase_deg", "waveguide_phase_deg",
              "waveguide_delay_ns", "predicted_phase_deg", "predicted_type"]
    with open(out / "phase_estimates.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{r[k]:.4g}" if isinstance(r[k], float) and np.isfinite(r[k])
                            else ("" if isinstance(r[k], float) else r[k])) for k in fields})

    # 3. 位相と高さの関係（深さ DEPTH_M）
    slopes = []
    for tg in ("rock", "void"):
        for face in ("top", "bottom"):
            q = [r for r in rows if r["target"] == tg and r["face"] == face and r["group"] != "slab"
                 and r["depth_m"] is not None and np.isclose(r["depth_m"], DEPTH_M) and np.isfinite(r["phi_deg"])]
            for wv in sorted({r["width_m"] for r in q}):
                g = sorted([r for r in q if np.isclose(r["width_m"], wv)], key=lambda r: r["height_m"])
                if len(g) < 3:
                    continue
                h = np.array([r["height_m"] for r in g])
                ph = unwrap_deg(np.array([r["phi_deg"] for r in g]))
                coef, cov = np.polyfit(h, ph, 1, cov=True)
                sl, se = float(coef[0]), float(math.sqrt(cov[0, 0]))
                rms = float(np.sqrt(np.sum((ph - np.polyval(coef, h)) ** 2) / (len(g) - 2)))
                mod = math.nan
                if face == "bottom":
                    rb = slab_beta(wv, f_pk, eps_t[tg], eps_b)
                    mod = math.degrees(2 * (rb[0] - rb[1])) if rb else math.nan
                slopes.append(dict(target=tg, face=face, width_m=wv, n_heights=len(g),
                                   slope_obs_deg_per_m=sl, slope_se_deg_per_m=se, residual_rms_deg=rms,
                                   slope_model_deg_per_m=mod))
    with open(out / "phase_slope.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(slopes[0].keys()))
        w.writeheader()
        for s in slopes:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) and np.isfinite(v)
                            else ("" if isinstance(v, float) else v)) for k, v in s.items()})

    # 図
    plot_phase_vs_height(rows, "rock", PANEL_WIDTHS_M["rock"],
                         lambda w_, h_, rf: fresnel_strip_phase(w_, rf)
                         + slab_phase_and_delay(w_, h_, f_pk, eps_t["rock"], eps_b)[0], out / "rock_bottom_phase")
    plot_phase_vs_height(rows, "void", PANEL_WIDTHS_M["void"],
                         lambda w_, h_, rf: fresnel_strip_phase(w_, rf), out / "void_bottom_phase")
    plot_top(rows, out / "top_phase_fresnel")
    plot_slope(slopes, out / "phase_slope")
    lam0, h_ant = float(fc["wavelength_m"]), float(fc["antenna_height_m"])
    plot_type_map(rows,
                  lambda w_, h_, rf: fresnel_strip_phase(w_, rf)
                  + slab_phase_and_delay(w_, h_, f_pk, eps_t["rock"], eps_b)[0],
                  lambda dep, h_: math.sqrt(lam0 * (h_ant + dep / math.sqrt(eps_b) + h_ / math.sqrt(eps_t["rock"])) / 2),
                  out / "type_map_predicted")

    # 要約
    summary = dict(script=dict(name=Path(__file__).name, version=VERSION), analysis_dir=str(adir),
                   created=datetime.now().astimezone().isoformat(timespec="seconds"),
                   frequency_hz=f_pk, eps_background=eps_b, eps_target=eps_t, search_ns=SEARCH_NS,
                   depth_m_for_slope=DEPTH_M, rotation_rho_negative_from_deg=phi_flip)
    for tg in ("rock",):
        q = [r for r in rows if r["target"] == tg and r["face"] == "bottom" and r["type"] in (1, 2)
             and r["predicted_type"] != ""]
        hit = sum(r["predicted_type"] == r["type"] for r in q)
        t2 = [r for r in q if r["type"] == 2]
        summary[f"{tg}_bottom_predicted_type"] = dict(n=len(q), agree=hit, type2_n=len(t2),
                                                       type2_agree=sum(r["predicted_type"] == 2 for r in t2))
        print(f"{tg} bottom: predicted Type agrees {hit}/{len(q)}, Type 2 {summary[f'{tg}_bottom_predicted_type']['type2_agree']}/{len(t2)}")
        for dep in TYPE_MAP_DEPTHS_M:
            qd = [r for r in q if np.isclose(r["depth_m"], dep)]
            hd = sum(r["predicted_type"] == r["type"] for r in qd)
            summary[f"{tg}_bottom_predicted_type"][f"depth_{dep:g}m"] = dict(n=len(qd), agree=hd)
            print(f"  depth {dep:g} m: {hd}/{len(qd)}")
    sb = [s for s in slopes if s["target"] == "rock" and s["face"] == "bottom"]
    for name, sel in (("narrow", [s for s in sb if s["width_m"] <= NARROW_MAX_W_M + 1e-9]), ("all", sb)):
        o = np.array([s["slope_obs_deg_per_m"] for s in sel])
        m = np.array([s["slope_model_deg_per_m"] for s in sel])
        summary[f"rock_bottom_slope_corr_{name}"] = float(np.corrcoef(o, m)[0, 1]) if len(sel) > 2 else None
    for s in sb:
        print(f"  w = {s['width_m']:4.2f} m: slope obs {s['slope_obs_deg_per_m']:7.1f} ± {s['slope_se_deg_per_m']:4.1f} °/m "
              f"(rms {s['residual_rms_deg']:4.1f}°), "
              f"model {s['slope_model_deg_per_m']:6.1f} °/m")
    print(f"  corr (w <= {NARROW_MAX_W_M:g} m) = {summary['rock_bottom_slope_corr_narrow']:.3f}, "
          f"corr (all) = {summary['rock_bottom_slope_corr_all']:.3f}")
    (out / "phase_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"written: {out}")


if __name__ == "__main__":
    main()
