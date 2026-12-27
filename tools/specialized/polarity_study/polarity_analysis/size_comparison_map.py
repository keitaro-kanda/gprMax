#!/usr/bin/env python3
"""
size_comparison_map.py  --  極性予想マップと、観測された空洞・岩塊のサイズの比較（考察 4.3 節）
=========================================================================================

底面エコーが Type 2 になると予想される範囲（原稿 Fig. 12、14 と同じ式）に、文献の空洞・岩塊の幅（直径）と
高さを重ねる。文献の深さは使わず、深さ 1、2、4 m を仮定する。

    python size_comparison_map.py

実行すると解析フォルダ（analysis_settings.json があるフォルダ）を尋ねる（Enter だけで既定値）。
アンテナの高さ、誘電率、波長、スペクトルのピーク周波数は analysis_settings.json から読む。

予想の式（既存のスクリプトの関数をそのまま使う）
  空洞：corner_delay_map.corner_delay の dt が dt_c 以下なら Type 2
  岩塊：waveguide_phase の「フレネル帯の位相 + 導波路の位相の進み」の cos が負なら Type 2

ほかの周波数（参考）
  送信波形は、500 MHz の波形を時間方向に 500 / f 倍に縮めた形と仮定する。スペクトルのピーク周波数は f / 500 倍、
  波長と dt_c は 500 / f 倍にする。誘電率、アンテナの高さ、深さは変えない。

出力（<解析フォルダ>/size_comparison/）
  void_size_0500MHz.png/.pdf など   空洞。dt の等高線（dark gray）、Type 2 の範囲（blue の網掛け、境界は黒線）、文献値
  rock_size_0500MHz.png/.pdf など   岩塊。Type 2 の範囲と文献値。白抜きの点と破線（比の直線）は、幅と高さを入れ替えた（縦向きの）場合。
                                    Type 2 の範囲の境界（黒線）の値は、予想の位相（90° から 180° ごと）
  size_comparison.csv               文献の点（平均または代表値）ごとの、予想した Type
岩塊の図の light gray の範囲は、位相の進みが N_CYCLE_MAX 周期を超え、Type 1 と 2 が高さとともに細かく入れ替わる範囲。
Thomas+2025 の直径の最小と最大は、同文献の Fig. 2B から読み取った値（キャプションにも書くこと）。
Di+2016 の高さの最小値（0.001 m）までのバーは、図の範囲の外なので途中で切れる。
破線の枠はシミュレーションで計算した範囲（500 MHz の図だけ）。枠の外は予想の式の外挿。
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ask_input import ask_path                                   # noqa: E402
from corner_delay_map import (corner_delay, DT_C_NS, DELAY_LEVELS_NS, COLOR_DELAY, LW_DELAY, LW_BOUNDARY,  # noqa: E402
                              CAMPAIGN_DIR, ANALYSIS_NAME)
from waveguide_phase import fresnel_strip_phase, slab_beta       # noqa: E402

import figure_style  # noqa: E402
figure_style.apply()
import matplotlib.pyplot as plt                    # noqa: E402
from matplotlib.lines import Line2D                # noqa: E402
from matplotlib.patches import Patch, Rectangle    # noqa: E402
from matplotlib.ticker import FuncFormatter        # noqa: E402

VERSION = "1.3.4"
# =============================================================================
# 設定
# =============================================================================
DEPTHS_M = [1.0, 2.0, 4.0]          # 仮定する深さ
F_NOMINAL_MHZ = 500.0               # シミュレーションの公称周波数
FREQS_MHZ = [
    500.0,     # ノミナル（CE-3、CE-4 の LPR CH2 を想定した計算）
    800.0,     # CE-7 LPR の高周波チャンネルの中心周波数（帯域 100-1500 MHz）。Shen, 2025, Space Science Reviews
    1250.0,    # LUPEX の WaSSPeR。文献の帯域 0.5-2 GHz の中央の値。Ohtake, 2026, 57th LPSC (#1377)
]
AXIS_LIM_M = {"void": ((0.2, 50.0), (0.2, 50.0)),      # 横軸（幅）、縦軸（高さ）の範囲
              "rock": ((0.02, 30.0), (0.02, 30.0))}
N_GRID = {"void": 400, "rock": 900}                    # 予想を計算する格子の数（1 軸あたり）
N_CYCLE_MAX = 4      # 岩塊の導波路の位相の進みがこの周期数を超える範囲は、縞が細かすぎるので灰色で塗る
PHASE_LABELS_DEG = [90, 270, 450]        # 岩塊の図で値を書く境界線の位相 [°]。これより左上は線の間隔が狭いので書かない
PHASE_LABEL_W_M = 0.068                  # その値を書く幅 [m]
FORMATS = ["png", "pdf"]

# シミュレーションで計算した範囲 (幅の最小, 最大, 高さの最小, 最大) [m]（原稿の表 2）
SIM_RANGE_M = {"void": {1.0: (0.3, 6.0, 1.2, 3.0), 2.0: (0.3, 6.0, 0.3, 6.0), 4.0: (0.3, 6.0, 1.2, 3.0)},
               "rock": {1.0: (0.2, 4.0, 0.5, 1.25), 2.0: (0.2, 4.0, 0.125, 2.5), 4.0: (0.2, 4.0, 0.5, 1.25)}}

# =============================================================================
# 文献値（単位は m。図から読み取った値は、Thomas+2025 の直径の最小・最大だけ）
# =============================================================================
# 点：w、h は (最小, 平均または代表値, 最大)。範囲がないものは最小と最大を None にする
POINTS = {
    "void": [
        # Miyamoto, 2005, Geophysical Research Letters。溶岩洞（富士山麓）。水平の大きさ 約 5 m、高さ 約 2 m
        dict(label="Miyamoto et al. (2005)", w=(None, 5.0, None), h=(None, 2.0, None), color="tab:orange", marker="o"),
        # Zhou, 2025, The Astrophysical Journal。CE-4 の溶岩洞の候補。最大の幅 約 26 m、高さ 約 16 m
        dict(label="Zhou et al. (2025)", w=(None, 26.0, None), h=(None, 16.0, None), color="r", marker="s"),
        # Zhi, 2026, Journal of Geophysical Research: Planets。中国カシュガルの空洞。入口の幅 約 1.6 m、高さ 約 2.3 m
        dict(label="Zhi et al. (2026)", w=(None, 1.6, None), h=(None, 2.3, None), color="tab:green", marker="^"),
    ],
    "rock": [
        # Di, 2016, Planetary and Space Science。CE-3 の 582 個。最小と最大は Table 2。
        # 平均は Table 2 の 7 地点の平均を個数で重み付けした値（論文に全体の平均は書かれていない）
        dict(label="Di et al. (2016)", w=(0.050, 0.131, 1.533), h=(0.001, 0.034, 0.359), color="r", marker="o"),
        # Nagori, 2024, Planetary and Space Science。West crater 周辺。直径 6466 個、高さ 6093 個（3.1 節）
        dict(label="Nagori et al. (2024)", w=(1.04, 1.59, 8.03), h=(0.04, 0.39, 3.74), color="g", marker="s"),
        # Thomas, 2025, 56th LPSC (#2453)。南極域 Nobile Rim 1 の、高さを測れた 91 個。高さは本文の値。
        # 直径の平均は、本文の回帰式 h = 0.46 D - 0.45 に高さの平均 1.42 m を入れて求めた値。
        # 直径の最小と最大は Fig. 2B の点から読み取った値（本文に数値はない）
        dict(label="Thomas et al. (2025)", w=(2.62, 4.07, 7.42), h=(0.02, 1.42, 7.51), color="b", marker="^"),
    ],
}
# 高さ/幅の比が示されている文献：h = ratio * w の直線を、w の範囲 w_range に引く
RATIO_LINES = {
    "void": [],
    "rock": [
        # Demidov, 2014, Solar System Research。高さ/最大径の平均 0.54。対象の直径は 10 cm から 1-2 m（上限は 2 m とした）
        dict(label="Demidov & Basilevsky (2014)", ratio=0.54, w_range=(0.10, 2.0), color="y", ls="-"),
        # Watkins, 2019, Journal of Geophysical Research: Planets。高さ/最大径 0.5（3.2 節）。
        # 範囲は、検出限界の約 2 m（Fig. 2 の説明文）から最大 22.1 m（Table 2）
        dict(label="Watkins et al. (2019)", ratio=0.5, w_range=(2.0, 22.1), color="m", ls="-"),

    ],
}
# 高さだけがわかっている文献：高さ一定の直線
HEIGHT_LINES = {
    "void": [
        # Ding, 2021, Earth, Planets and Space。CE-3 の空洞の候補。高さ 約 3.1 m。幅は決まっていない
        dict(label="Ding et al. (2021)", h=3.1, color="tab:purple", ls="-"),
    ],
    "rock": [],
}


# =============================================================================
# 予想
# =============================================================================
class Model:
    """周波数 f_mhz での予想。cfg は analysis_settings.json から読んだ値"""

    def __init__(self, cfg, f_mhz):
        s = f_mhz / F_NOMINAL_MHZ
        self.cfg = cfg
        self.f_pk = cfg["f_pk"] * s
        self.lam0 = cfg["lam0"] / s
        self.dt_c = DT_C_NS / s

    def void_delay(self, w, h, d):
        c = self.cfg
        return corner_delay(w, h, d, c["h_ant"], c["eps_b"], c["eps_t"]["void"])[2]

    def rock_phase(self, w, h, d):
        """w（1 次元）と h（1 次元）の格子での (フレネル帯の位相 + 導波路の位相, 導波路の位相) [rad]。形は (h, w)"""
        c = self.cfg
        eps_t, eps_b = c["eps_t"]["rock"], c["eps_b"]
        w, h = np.atleast_1d(w).astype(float), np.atleast_1d(h).astype(float)
        dk = np.array([kt - beta for kt, beta in (slab_beta(x, self.f_pk, eps_t, eps_b) for x in w)])
        r_f = np.sqrt(self.lam0 * (c["h_ant"] + d / math.sqrt(eps_b) + h / math.sqrt(eps_t)) / 2)
        # フレネル帯の位相は w / r_F だけで決まるので、表を作って補間する
        q = np.geomspace(w.min() / r_f.max() * 0.99, w.max() / r_f.min() * 1.01, 4000)
        tab = np.array([fresnel_strip_phase(x, 1.0) for x in q])
        phi_f = np.interp(np.log(w[None, :] / r_f[:, None]), np.log(q), tab)
        adv = 2 * h[:, None] * dk[None, :]
        return np.radians(phi_f) + adv, adv

    def predicted_type(self, target, w, h, d):
        if target == "void":
            return 2 if self.void_delay(w, h, d) <= self.dt_c else 1
        return 2 if np.cos(self.rock_phase(w, h, d)[0][0, 0]) < 0 else 1


# =============================================================================
# 図
# =============================================================================
def err(v):
    """(最小, 中心, 最大) を errorbar の形にする"""
    return None if v[0] is None else [[v[1] - v[0]], [v[2] - v[1]]]


def draw_background(ax, model, target, d):
    (x0, x1), (y0, y1) = AXIS_LIM_M[target]
    ww, hh = np.geomspace(x0, x1, N_GRID[target]), np.geomspace(y0, y1, N_GRID[target])
    if target == "void":
        W, H = np.meshgrid(ww, hh)
        dt = model.void_delay(W, H, d)
        ax.contourf(ww, hh, dt, levels=[-1.0, model.dt_c], colors=["tab:blue"], alpha=0.18)
        ax.contour(ww, hh, dt, levels=[model.dt_c], colors="k", linewidths=LW_BOUNDARY)
        cs = ax.contour(ww, hh, dt, levels=DELAY_LEVELS_NS, colors=COLOR_DELAY, linewidths=LW_DELAY)
        j = int(np.argmin(np.abs(hh - 0.45)))        # 等高線の値を書く高さ
        pos = [(float(np.interp(lev, dt[j], ww)), hh[j]) for lev in DELAY_LEVELS_NS]
        ax.clabel(cs, inline=True, inline_spacing=4, fmt=lambda v: f"{v:g}", manual=pos)
    else:
        phase, adv = model.rock_phase(ww, hh, d)
        many = adv > 2 * math.pi * N_CYCLE_MAX
        c = np.ma.masked_where(many, np.cos(phase))
        deg = np.ma.masked_where(many, np.degrees(phase))
        ax.contourf(ww, hh, many.astype(float), levels=[0.5, 1.5], colors=["0.85"])
        ax.contourf(ww, hh, c, levels=[-1.5, 0.0], colors=["tab:blue"], alpha=0.18)
        cs = ax.contour(ww, hh, deg, levels=np.arange(90, 360 * N_CYCLE_MAX + 90, 180), colors="k", linewidths=1.0)
        j = int(np.argmin(np.abs(ww - PHASE_LABEL_W_M)))        # 位相の値を書く幅
        pos = [(ww[j], float(np.interp(v, np.degrees(phase[:, j]), hh))) for v in PHASE_LABELS_DEG]
        ax.clabel(cs, levels=PHASE_LABELS_DEG, inline=True, inline_spacing=2, fmt=lambda v: f"{v:g}°", manual=pos)


def plot_map(model, target, f_mhz, out: Path):
    fig, axes = plt.subplots(1, len(DEPTHS_M), figsize=(5.6 * len(DEPTHS_M), 5.8), sharey=True)
    xlim, ylim = AXIS_LIM_M[target]
    nominal = math.isclose(f_mhz, F_NOMINAL_MHZ)
    for ax, d in zip(axes, DEPTHS_M):
        ax.set_xscale("log")
        ax.set_yscale("log")
        draw_background(ax, model, target, d)
        if nominal:
            a, b, c, e = SIM_RANGE_M[target][d]
            ax.add_patch(Rectangle((a, c), b - a, e - c, fill=False, ec="0.3", ls="--", lw=1.6, zorder=3))
        for q in HEIGHT_LINES[target]:
            ax.axhline(q["h"], color=q["color"], ls=q["ls"], lw=2.5, zorder=4)
        for q in RATIO_LINES[target]:
            w = np.array(q["w_range"])
            ax.plot(w, q["ratio"] * w, color=q["color"], ls=q["ls"], lw=3, zorder=4)
            if target == "rock":                     # 縦向き（幅と高さを入れ替えた場合）は破線
                ax.plot(q["ratio"] * w, w, color=q["color"], ls="--", lw=3, zorder=4)
        for q in POINTS[target]:
            kw = dict(fmt=q["marker"], ms=10, color=q["color"], ecolor=q["color"], elinewidth=1.8, capsize=4)
            ax.errorbar(q["w"][1], q["h"][1], xerr=err(q["w"]), yerr=err(q["h"]), zorder=6, **kw)
            if target == "rock":                     # 縦向き（幅と高さを入れ替えた場合）は白抜き
                ax.errorbar(q["h"][1], q["w"][1], xerr=err(q["h"]), yerr=err(q["w"]), zorder=5, mfc="white", mew=2.0, **kw)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_title(f"d = {d:g} m")
        ax.set_xlabel("Width or diameter (m)")
    axes[0].set_ylabel("Height (m)")

    hd = [Line2D([], [], ls="none", marker=q["marker"], ms=10, color=q["color"], label=q["label"]) for q in POINTS[target]]
    hd += [Line2D([], [], color=q["color"], ls=q["ls"], lw=3, label=q["label"])
           for q in HEIGHT_LINES[target] + RATIO_LINES[target]]
    if target == "rock":
        hd.append(Line2D([], [], ls="none", marker="o", ms=10, mfc="white", mec="0.3", mew=2.0, label="Upright"))
        hd.append(Line2D([], [], color="k", ls="--", lw=3, label="Upright (ratio)"))
        hd.append(Patch(facecolor="0.85", label="Type 1/2 alternate"))
    else:
        hd.append(Line2D([], [], color=COLOR_DELAY, lw=LW_DELAY, label=r"$\Delta t$ (ns)"))
    hd.append(Patch(facecolor="tab:blue", alpha=0.18, edgecolor="k", label="Predicted Type 2"))
    if nominal:
        hd.append(Line2D([], [], color="0.3", ls="--", lw=1.6, label="Simulated range"))
    axes[-1].legend(handles=hd, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, title=f"{f_mhz:g} MHz")
    fig.tight_layout()
    for ext in FORMATS:
        fig.savefig(out.with_suffix("." + ext), dpi=150, bbox_inches="tight")
    return fig


# =============================================================================
# main
# =============================================================================
def load_config(p_set: Path):
    s = json.loads(p_set.read_text(encoding="utf-8"))
    fc = s["fresnel_constants"]
    return dict(h_ant=float(fc["antenna_height_m"]), eps_b=float(fc["eps_background"]),
                eps_t={k: float(v) for k, v in fc["eps_target"].items()}, lam0=float(fc["wavelength_m"]),
                f_pk=float(s["transmitted_waveform"]["spectrum"]["peak_hz"]))


def main():
    adir = ask_path("解析フォルダ", CAMPAIGN_DIR / "analysis" / ANALYSIS_NAME)
    p_set = adir / "analysis_settings.json"
    if not p_set.exists():
        sys.exit(f"not found: {p_set}")
    cfg = load_config(p_set)
    out = adir / "size_comparison"
    out.mkdir(parents=True, exist_ok=True)
    print(f"settings : {cfg}")

    table = []
    for f in FREQS_MHZ:
        model = Model(cfg, f)
        print(f"f = {f:g} MHz: peak {model.f_pk * 1e-6:.0f} MHz, wavelength {model.lam0:.3f} m, dt_c {model.dt_c:.3f} ns")
        for target in ("void", "rock"):
            plt.close(plot_map(model, target, f, out / f"{target}_size_{f:04.0f}MHz"))
            for q in POINTS[target]:
                poses = [("as_is", q["w"][1], q["h"][1])]
                if target == "rock":
                    poses.append(("upright", q["h"][1], q["w"][1]))
                for name, w, h in poses:
                    for d in DEPTHS_M:
                        table.append([f"{f:g}", target, q["label"], name, f"{d:g}", f"{w:g}", f"{h:g}",
                                      model.predicted_type(target, w, h, d)])
        # 高さだけの文献（空洞）：Type 1 と予想される幅の下限（dt = dt_c になる幅）
        for q in HEIGHT_LINES["void"]:
            ww = np.geomspace(0.01, 50, 20000)
            lim = [float(np.interp(model.dt_c, model.void_delay(ww, q["h"], d), ww)) for d in DEPTHS_M]
            print(f"  {q['label']} (h = {q['h']:g} m): Type 1 if w > "
                  + ", ".join(f"{x:.2f} m (d = {d:g} m)" for x, d in zip(lim, DEPTHS_M)))
    with open(out / "size_comparison.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["frequency_mhz", "target", "reference", "orientation", "depth_m", "width_m", "height_m", "predicted_type"])
        w.writerows(table)
    print(f"written: {out}")


if __name__ == "__main__":
    main()