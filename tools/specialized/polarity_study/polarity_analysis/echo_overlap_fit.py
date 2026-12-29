#!/usr/bin/env python3
"""
echo_overlap_fit.py  --  空洞の底面エコーへの、二つの波の重ね合わせの当てはめ（考察 4.1 節）
=========================================================================================

合成波形テスト（echo_overlap_test.py）と同じ形の式を、シミュレーションの底面エコー x(t) に当てはめ、
底面エコー R_B に対する角エコー R_C の遅れ dt と振幅比 a を読み取る。時間差モデル（corner_delay_map.py）
の dt と比べるため。

    x(t) ~ A s(t - t1) + B s(t - t2)        dt = t2 - t1、 a = B / A

  時間窓 tau ± T_w の中で、A と B は最小二乗で求め、t1 と t2 は格子を総当たりして残差が最小の組を選ぶ。
  t1 - tau は ±T1_RANGE_NS（t' の範囲と同じ）、dt は DT_MIN_NS〜DT_MAX_NS（R_C は R_B より必ず遅れる）、
  刻みは STEP_NS。空洞の R_B は P-N-P なので、A < 0 の組だけから選ぶ（A >= 0 の格子点は使わない）。
  残差 = sqrt(1 - 説明できたエネルギー / x の窓内のエネルギー)（当てはめで説明できない振幅の割合）。
  信頼できる当てはめ: 残差 <= RESID_MAX、a < 0（空洞では R_C が R_B と逆極性）、dt が範囲の端に張り付いていない。
  当てはめた (a, dt) で合成波形 s(t) + a s(t - dt) を作り、2.5 節の方法で判定した Type も記録する
  （R_B の極性は期待どおりとした場合）。

    python echo_overlap_fit.py

実行すると解析フォルダ（traces.npz、polarity_results.csv、analysis_settings.json があるフォルダ）を尋ねる
（既定は analyze_polarity.py の CAMPAIGN_DIR / analysis / ANALYSIS_NAME。Enter だけで既定値）。
モデルの dt と予想した Type は corner_delay_map.py の式と境界（DT_C_NS）で計算する。

出力（<解析フォルダ>/overlap_fit/）
  overlap_fit.csv            ケースごとの当てはめの結果、モデルの dt、予想した Type、合成波形の Type
  overlap_fit_summary.json   設定と、深さごとの件数
  fit_vs_model_delay.png/.pdf  横軸 モデルの dt、縦軸 当てはめた dt（信頼できるケース、深さで色分け、1:1 の線。
                             軸は COMPARE_MAX_NS まで）
  fit_vs_model_delay_by_width.png/.pdf  同じ点を、深さをマーカーの種類（DEPTH_MARKER）、幅を色、高さを色の濃さ（低いほど薄い）
                             で分けた図。凡例は図の右の外、その下に濃さの向きを示す灰色のバー（両端に高さの最小と最大）
  cases/<case>.png/.pdf      Type 1、2 で予想と合わなかったケース（代表例）
  cases/others/<深さ>/<高さ>/<case>.png/.pdf  それ以外のケース
    左：時間窓の底面エコー x(t)（黒）、当てはめた波形の合計（red）、第 1 項（blue の破線、R_B）、
        第 2 項（green の点線、R_C）、時間窓（灰色の帯）。右：残差の総当たりマップ（横軸 t1 - tau、
        縦軸 dt。各点の a は最小二乗の最良値で、タイトルは Residual (best a)）。最小の点に white の星、モデルの dt に dark gray の破線。R_B が N-P-N（A >= 0）になる格子点は描かない（白）

図にはグリッド線と補助目盛りを描く（figure_style.py）。複数パネルの図にパネル番号は付けない。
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

import polarity_core as pc                                 # noqa: E402
from ask_input import ask_path                             # noqa: E402
from echo_overlap_test import load_inputs, Synth           # noqa: E402
from corner_delay_map import corner_delay, DT_C_NS         # noqa: E402

try:
    from analyze_polarity import CAMPAIGN_DIR, ANALYSIS_NAME
except Exception:                      # pragma: no cover
    CAMPAIGN_DIR, ANALYSIS_NAME = Path("."), "ncc_v02"

import figure_style  # noqa: E402
figure_style.apply()
import matplotlib.pyplot as plt        # noqa: E402

VERSION = "1.3.1"
# =============================================================================
# 設定
# =============================================================================
T1_RANGE_NS = 0.45                 # t1 - tau の範囲 [ns]（t' の範囲 |t' - tau| <= 0.45 ns と同じ）
DT_MIN_NS, DT_MAX_NS = 0.05, 2.0   # dt の範囲 [ns]
STEP_NS = 0.01                     # t1 と dt の刻み [ns]
RESID_MAX = 0.20                   # 信頼できる当てはめの残差の上限（説明できないエネルギー 4% 以下。分布の切れ目 0.17〜0.26 の間）
DEPTH_COLOR = {1.0: "tab:blue", 2.0: "tab:orange", 4.0: "tab:green"}
DEPTH_MARKER = {1.0: "o", 2.0: "s", 4.0: "^"}   # 深さと幅で分けた図のマーカー（幅は matplotlib の既定の色を順に使う）
SHADE_MIN = 0.3                    # 同じ図で、最も低い高さの点に残す幅の色の割合（最も高い点は元の色）
COLOR_RB, COLOR_RC, COLOR_FIT = "tab:blue", "tab:green", "r"
COLOR_WINDOW, COLOR_MODEL = "0.9", "0.3"
PLOT_MARGIN_NS = 0.5               # 波形の図で時間窓の外に描く幅 [ns]
COMPARE_MAX_NS = 2.5               # まとめの図の軸の上限 [ns]。当てはめの dt の上限（DT_MAX_NS）を大きく超える
                                   # モデルの dt のケースは、第 2 項が時間窓の外の別の波に合うので描かない
FORMATS = ["png", "pdf"]


# =============================================================================
# 当てはめ
# =============================================================================
def fit_pair(x, dt, tau, t_w, tpl):
    """二つの波の当てはめ。結果の dict と、残差マップ（[t1, dt]）を返す"""
    t = np.arange(x.size) * dt
    m = (t >= tau - t_w) & (t <= tau + t_w)
    tt, xx = t[m], x[m]
    step = STEP_NS * 1e-9
    n1 = int(round(T1_RANGE_NS / STEP_NS))
    k_lo, k_hi = int(round(DT_MIN_NS / STEP_NS)), int(round(DT_MAX_NS / STEP_NS))
    offs = np.arange(-n1, n1 + k_hi + 1) * step                     # tau からのずれ（第 1 項・第 2 項で共通）
    sk = np.array([np.interp(tt - tau - o, tpl.t_rel, tpl.s, left=0.0, right=0.0) for o in offs])
    g = sk @ sk.T
    b = sk @ xx
    e = float(xx @ xx)
    i = np.arange(2 * n1 + 1)[:, None]                              # t1 の添字
    j = i + np.arange(k_lo, k_hi + 1)[None, :]                      # t2 の添字
    gii, gjj, gij = g[i, i], g[j, j], g[i, j]
    det = gii * gjj - gij ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        A = (gjj * b[i] - gij * b[j]) / det
        B = (gii * b[j] - gij * b[i]) / det
        expl = A * b[i] + B * b[j]
    ok = np.isfinite(expl) & (A < 0)                                 # R_B は P-N-P（A < 0）
    resid = np.where(ok, np.sqrt(np.clip(1.0 - expl / e, 0.0, 1.0)), np.nan)
    q = np.unravel_index(np.nanargmin(resid), resid.shape)
    t1 = offs[q[0]]
    d = (q[1] + k_lo) * step
    res = dict(t1_ns=t1 * 1e9, dt_fit_ns=d * 1e9, A=float(A[q]), B=float(B[q]), a=float(B[q] / A[q]),
               resid=float(resid[q]), at_bound=bool(q[1] + k_lo >= k_hi))
    axes_ns = (offs[:2 * n1 + 1] * 1e9, np.arange(k_lo, k_hi + 1) * STEP_NS)
    return res, resid, axes_ns


def synth_type(syn: Synth, a, d_ns, rho_min, transmitted):
    """当てはめた (a, dt) の合成波形 s(t) + a s(t - dt) を 2.5 節の方法で判定した Type"""
    y = syn.wave(0.0) + a * syn.wave(d_ns * 1e-9)
    r = pc.ncc_face(y, syn.dt, syn.tpl, syn.tau, syn.t_w_s, syn.lag_max_s)
    obs = pc.observed_polarity(r.rho_best, transmitted)
    typ, _ = pc.classify(rho_best=r.rho_best, observed=obs, expected=transmitted, overlap=False,
                         out_of_range=r.out_of_range, rho_min=rho_min)
    return int(typ)


# =============================================================================
# 図
# =============================================================================
def save(fig, base: Path):
    base.parent.mkdir(parents=True, exist_ok=True)
    for ext in FORMATS:
        fig.savefig(base.parent / f"{base.name}.{ext}", dpi=150, bbox_inches="tight")   # 名前の小数点を残す
    plt.close(fig)


def plot_case(row, x, dt, tau, t_w, tpl, resid, axes_ns, out: Path):
    t = np.arange(x.size) * dt
    lo, hi = tau - t_w - PLOT_MARGIN_NS * 1e-9, tau + t_w + PLOT_MARGIN_NS * 1e-9
    m = (t >= lo) & (t <= hi)
    tn = (t[m] - tau) * 1e9
    c1 = row["A"] * np.interp(t[m] - tau - row["t1_ns"] * 1e-9, tpl.t_rel, tpl.s, left=0.0, right=0.0)
    c2 = row["B"] * np.interp(t[m] - tau - (row["t1_ns"] + row["dt_fit_ns"]) * 1e-9, tpl.t_rel, tpl.s,
                              left=0.0, right=0.0)
    sc = np.max(np.abs(x[m])) or 1.0
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.4), gridspec_kw=dict(width_ratios=[1.25, 1]))
    a1.axvspan(-t_w * 1e9, t_w * 1e9, color=COLOR_WINDOW, lw=0, zorder=0)
    a1.plot(tn, c1 / sc, color=COLOR_RB, ls="--", lw=1.2, label=r"$R_{\rm B}$", zorder=2)
    a1.plot(tn, c2 / sc, color=COLOR_RC, ls=":", lw=1.6, label=r"$R_{\rm C}$", zorder=2)
    a1.plot(tn, x[m] / sc, color="k", lw=1.6, label=r"s$_{\mathrm{obs}}$(t)", zorder=3)   # 原稿の s_obs(t)。コードの中では x
    a1.plot(tn, (c1 + c2) / sc, color=COLOR_FIT, lw=1.4, label="Fit", zorder=4)
    a1.text(0.02, 0.04, f"a = {row['a']:+.2f}, $\\Delta t$ = {row['dt_fit_ns']:.2f} ns\nresidual = {row['resid']:.2f}",
            transform=a1.transAxes, ha="left", va="bottom")
    a1.set_xlim(tn[0], tn[-1])
    a1.set_xlabel(r"$t - \tau$ (ns)")
    a1.set_ylabel("Normalized amplitude")
    a1.set_title(f"d {row['depth_m']:g} m, h {row['height_m']:g} m, w {row['width_m']:g} m")
    a1.legend(loc="upper right", frameon=False)
    t1a, dta = axes_ns
    pm = a2.pcolormesh(t1a, dta, np.ma.masked_invalid(resid.T), cmap="viridis", vmin=0, vmax=1, shading="nearest",
                       rasterized=True)                                   # A >= 0 の格子点は描かない
    a2.plot(row["t1_ns"], row["dt_fit_ns"], marker="*", ms=18, color="w", mec="k", mew=0.8, ls="none")
    if dta[0] <= row["dt_model_ns"] <= dta[-1]:
        a2.axhline(row["dt_model_ns"], color=COLOR_MODEL, ls="--", lw=1.5)
    a2.grid(False)
    a2.set_xlabel(r"$t_1 - \tau$ (ns)")
    a2.set_ylabel(r"$\Delta t$ (ns)")
    a2.set_title("Residual (best a)")                                   # 各格子点で a（と A）は最小二乗の最良値
    fig.colorbar(pm, ax=a2).set_label("Residual")
    fig.tight_layout()
    save(fig, out)


def plot_compare(rows, out: Path):
    q = [r for r in rows if r["reliable"] and r["dt_model_ns"] <= COMPARE_MAX_NS]
    n_out = sum(r["reliable"] and r["dt_model_ns"] > COMPARE_MAX_NS for r in rows)
    print(f"fit_vs_model_delay: {len(q)} reliable cases drawn, {n_out} with model dt > {COMPARE_MAX_NS:g} ns not drawn")
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    vmax = COMPARE_MAX_NS
    ax.plot([0, vmax], [0, vmax], color="k", ls="--", lw=1.2, label="1:1")
    for d, col in DEPTH_COLOR.items():
        s = [r for r in q if math.isclose(r["depth_m"], d)]
        if s:
            ax.scatter([r["dt_model_ns"] for r in s], [r["dt_fit_ns"] for r in s], s=50, color=col,
                       label=f"d = {d:g} m", zorder=3)
    ax.set_xlim(0, vmax)
    ax.set_ylim(0, vmax)
    ax.set_aspect("equal")
    ax.set_xlabel(r"Model $\Delta t$ (ns)")
    ax.set_ylabel(r"Fitted $\Delta t$ (ns)")
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    save(fig, out)


def plot_compare_by_width(rows, out: Path):
    """fit_vs_model_delay と同じ点を、深さをマーカーの種類、幅を色、高さを色の濃さで分けて描く"""
    from matplotlib.lines import Line2D
    from matplotlib.colors import to_rgb, ListedColormap, Normalize
    from matplotlib.cm import ScalarMappable
    q = [r for r in rows if r["reliable"] and r["dt_model_ns"] <= COMPARE_MAX_NS]
    widths = sorted({r["width_m"] for r in q})
    wcol = {w: f"C{k % 10}" for k, w in enumerate(widths)}
    h_lo, h_hi = min(r["height_m"] for r in rows), max(r["height_m"] for r in rows)

    def shade(c, h):                     # 幅の色を white と混ぜる。最も低い高さで SHADE_MIN、最も高い高さで元の色
        f = SHADE_MIN + (1 - SHADE_MIN) * (h - h_lo) / (h_hi - h_lo)
        return tuple(1 - f * (1 - np.array(to_rgb(c))))

    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    vmax = COMPARE_MAX_NS
    ax.plot([0, vmax], [0, vmax], color="k", ls="--", lw=1.2)
    for r in sorted(q, key=lambda r: r["height_m"]):                    # 高い点を上に重ねる
        ax.scatter(r["dt_model_ns"], r["dt_fit_ns"], s=65, color=shade(wcol[r["width_m"]], r["height_m"]),
                   edgecolors=wcol[r["width_m"]], linewidths=1.0, marker=DEPTH_MARKER.get(r["depth_m"], "D"),
                   zorder=3, clip_on=False)                              # 軸の端の点も欠けずに描く。縁は元の色
    ax.set_xlim(0, vmax)
    ax.set_ylim(0, vmax)
    ax.set_aspect("equal")
    ax.set_xlabel(r"Model $\Delta t$ (ns)")
    ax.set_ylabel(r"Fitted $\Delta t$ (ns)")
    handles = [Line2D([], [], color="k", ls="--", lw=1.2, label="1:1")]
    handles += [Line2D([], [], ls="none", marker=DEPTH_MARKER.get(d, "D"), ms=8, color="0.3", label=f"d = {d:g} m")
                for d in sorted({r["depth_m"] for r in q})]
    handles += [Line2D([], [], ls="none", marker="o", ms=8, color=wcol[w], label=f"w = {w:g} m") for w in widths]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
    gray = ListedColormap([shade("0.2", h) for h in np.linspace(h_lo, h_hi, 256)])   # 濃さの向きを示す灰色のバー
    cax = ax.inset_axes([1.07, 0.0, 0.05, 0.28])
    cb = fig.colorbar(ScalarMappable(Normalize(h_lo, h_hi), gray), cax=cax, ticks=[h_lo, h_hi])
    cb.ax.set_yticklabels([f"h = {h_lo:g} m", f"h = {h_hi:g} m"])
    cb.ax.minorticks_off()
    fig.tight_layout()
    save(fig, out)


# =============================================================================
# main
# =============================================================================
def case_name(r):
    return f"void_depth{r['depth_m']:02.0f}m_H{r['height_m']:.3f}m_W{r['width_m']:.3f}m"


def main():
    adir = ask_path("解析フォルダ", CAMPAIGN_DIR / "analysis" / ANALYSIS_NAME)
    tpl, t_w_s, lag_max_s, rho_min, settings = load_inputs(adir)
    fc = settings["fresnel_constants"]
    h_ant, eps_b, eps_v = float(fc["antenna_height_m"]), float(fc["eps_background"]), float(fc["eps_target"]["void"])
    z = np.load(adir / "traces.npz")
    ids = {str(c): k for k, c in enumerate(z["case_ids"])}
    dt = float(z["dt"])
    with open(adir / "polarity_results.csv", newline="", encoding="utf-8") as fh:
        src = [r for r in csv.DictReader(fh) if r["target"] == "void" and r["face"] == "bottom"
               and r["group"] != "slab" and r["width_m"] not in ("", None)]
    out = adir / "overlap_fit"
    out.mkdir(parents=True, exist_ok=True)
    syn = Synth(tpl, t_w_s, lag_max_s, DT_MAX_NS * 1e-9)
    print(f"analysis : {adir}")
    print(f"fit      : |t1 - tau| <= {T1_RANGE_NS:g} ns, dt {DT_MIN_NS:g}-{DT_MAX_NS:g} ns, step {STEP_NS:g} ns; "
          f"A < 0 (R_B P-N-P); reliable: residual <= {RESID_MAX:g}, a < 0, dt not at the bound")

    rows = []
    for n, r in enumerate(sorted(src, key=lambda r: (float(r["depth_m"]), float(r["height_m"]), float(r["width_m"])))):
        if r["case_id"] not in ids:
            continue
        x = np.asarray(z["x"][ids[r["case_id"]]], float)
        tau = float(r["tau_ns"]) * 1e-9
        res, resid, axes_ns = fit_pair(x, dt, tau, t_w_s, tpl)
        d, h, w = float(r["depth_m"]), float(r["height_m"]), float(r["width_m"])
        inc, ret, dtm = corner_delay(w, h, d, h_ant, eps_b, eps_v)
        typ = int(r["type"])
        pred = 2 if dtm <= DT_C_NS else 1
        row = dict(case_id=r["case_id"], depth_m=d, height_m=h, width_m=w, type=typ, predicted_type=pred,
                   mismatch=bool(typ in (1, 2) and pred != typ), **res,
                   dt_inc_ns=float(inc), dt_ret_ns=float(ret), dt_model_ns=float(dtm))
        row["reliable"] = bool(row["resid"] <= RESID_MAX and row["a"] < 0 and not row["at_bound"])
        row["synth_type"] = synth_type(syn, row["a"], row["dt_fit_ns"], rho_min, tpl.polarity)
        rows.append(row)
        sub = out / "cases" if row["mismatch"] else out / "cases" / "others" / f"depth{d:02.0f}m" / f"H{h:.3f}m"
        plot_case(row, x, dt, tau, t_w_s, tpl, resid, axes_ns, sub / case_name(row))
        print(f"[{n + 1:3d}/{len(src)}] {case_name(row)}: dt fit {row['dt_fit_ns']:.2f} / model {dtm:.2f} ns, "
              f"a {row['a']:+.2f}, residual {row['resid']:.2f}{' (reliable)' if row['reliable'] else ''}"
              f"{' MISMATCH' if row['mismatch'] else ''}")

    plot_compare(rows, out / "fit_vs_model_delay")
    plot_compare_by_width(rows, out / "fit_vs_model_delay_by_width")
    keys = ["case_id", "depth_m", "height_m", "width_m", "type", "predicted_type", "mismatch", "t1_ns", "dt_fit_ns",
            "A", "B", "a", "resid", "reliable", "at_bound", "dt_inc_ns", "dt_ret_ns", "dt_model_ns", "synth_type"]
    with open(out / "overlap_fit.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(keys)
        for row in rows:
            wr.writerow([f"{row[k]:.4g}" if isinstance(row[k], float) else (int(row[k]) if isinstance(row[k], bool)
                         else row[k]) for k in keys])
    summary = {}
    for d in sorted({r["depth_m"] for r in rows}):
        g = [r for r in rows if math.isclose(r["depth_m"], d)]
        rel = [r for r in g if r["reliable"]]
        summary[f"{d:g}"] = dict(n=len(g), n_reliable=len(rel), n_mismatch=sum(r["mismatch"] for r in g),
                                 median_fit_over_model=(float(np.median([r["dt_fit_ns"] / r["dt_model_ns"] for r in rel]))
                                                        if rel else None))
        print(f"depth {d:g} m: {len(rel)}/{len(g)} reliable, median fit/model dt = "
              f"{summary[f'{d:g}']['median_fit_over_model']}")
    meta = dict(script=dict(name=Path(__file__).name, version=VERSION), analysis_dir=str(adir),
                created=datetime.now().astimezone().isoformat(timespec="seconds"),
                model="x(t) ~ A s(t - t1) + B s(t - t2); dt = t2 - t1; a = B / A; A < 0 (R_B P-N-P); window tau +/- T_w",
                t1_range_ns=T1_RANGE_NS, dt_range_ns=[DT_MIN_NS, DT_MAX_NS], step_ns=STEP_NS,
                reliable=dict(resid_max=RESID_MAX, a_negative=True, not_at_bound=True),
                t_w_s=t_w_s, lag_max_s=lag_max_s, dt_c_ns=DT_C_NS, by_depth=summary)
    (out / "overlap_fit_summary.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"written: {out}")


if __name__ == "__main__":
    main()