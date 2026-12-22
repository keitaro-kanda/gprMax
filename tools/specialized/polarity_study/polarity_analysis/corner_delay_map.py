#!/usr/bin/env python3
"""
corner_delay_map.py  --  底面エコーと角エコーの遅れ時間差のマップ（考察 4.1 節：エコーの重なり）
=====================================================================================

上面の角から出て底面で反射した角エコー R_C'（R_CL' と R_CR'。左右同時に届くのでまとめる）の、
底面エコー R_B に対する遅れ dt を、等価距離による近似で見積もる（Notion「底面エコーと角エコーの
遅れ時間差の見積もり」の式 (1)〜(5)）。

    D_top = h_antenna + d / sqrt(eps_regolith)
    D_ret = D_top + 2 h / sqrt(eps_target)
    dt_inc = [sqrt(D_top^2 + (w/2)^2) - D_top] / c     入射側（アンテナ -> 角）
    dt_ret = [sqrt(D_ret^2 + (w/2)^2) - D_ret] / c     戻り側（角 -> 底面 -> アンテナ）
    dt = dt_inc + dt_ret

空洞の R_C' は R_B と逆の極性なので、|a| >= 1 を仮定し、dt <= DT_C_NS（合成波形テストで逆極性・
|a| >= 1 のとき Type 2 になる dt の上限。t' の範囲 0.45 ns で 0.54 ns）なら Type 2 と予想する。
岩塊は R_C' が R_B と同じ極性なので予想はせず、dt のマップだけを描く。

    python corner_delay_map.py

実行すると解析フォルダ（polarity_results.csv と analysis_settings.json があるフォルダ）を尋ねる
（既定は analyze_polarity.py の CAMPAIGN_DIR / analysis / ANALYSIS_NAME。Enter だけで既定値）。
アンテナの高さと誘電率は analysis_settings.json の fresnel_constants から読む。

出力（<解析フォルダ>/corner_delay/）
  void_delay_map.png/.pdf    空洞の底面。深さ 1、2、4 m のパネル。dt の等高線（dark gray。値は LABEL_Y_M の高さで線の上に数字で書く）、
                             予想が Type 2 になる範囲（dt <= DT_C_NS。blue の網掛け、境界は黒の太線）、
                             シミュレーションの Type（点）、予想と合わないケース（白抜き。枠は Type の色）
  rock_delay_map.png/.pdf    岩塊の底面。dt の等高線とシミュレーションの Type（点）。予想の網掛けはなし
  corner_delay.csv           ケースごとの深さ、幅、高さ、dt_inc、dt_ret、dt、予想した Type（空洞のみ）、
                             シミュレーションの Type
  corner_delay_summary.json  設定と、深さごとの一致数（分母は Type 3 を含むケースの総数。Type 3 は予想できないので一致に数えない）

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

from ask_input import ask_path   # noqa: E402

try:
    from analyze_polarity import CAMPAIGN_DIR, ANALYSIS_NAME
except Exception:                      # pragma: no cover
    CAMPAIGN_DIR, ANALYSIS_NAME = Path("."), "ncc_v02"

import figure_style  # noqa: E402
figure_style.apply()
import matplotlib.pyplot as plt        # noqa: E402
from matplotlib.lines import Line2D    # noqa: E402
from matplotlib.patches import Patch   # noqa: E402

VERSION = "1.0.2"
# =============================================================================
# 設定
# =============================================================================
DT_C_NS = 0.54                          # 予想の境界（合成波形テスト、逆極性・|a| >= 1、t' の範囲 0.45 ns）
DEPTHS_M = [1.0, 2.0, 4.0]              # パネルの深さ
DELAY_LEVELS_NS = [0.25, 0.5, 1.0, 2.0, 3.0]   # dt の等高線の値 [ns]
COLOR_DELAY = "0.3"                     # dt の等高線（dark gray）
LW_DELAY, LW_BOUNDARY = 1.0, 2.0
# 等高線の値を書く高さ [m]（点の行の間。値は数字だけで、単位は凡例の Delta t (ns)。線に沿った向き）
LABEL_Y_M = {"void": 0.9, "rock": 0.375}
TYPE_COLOR = {1: "r", 2: "b", 3: "0.5"}
FORMATS = ["png", "pdf"]
C0 = 299792458.0


# =============================================================================
# 遅れ時間差
# =============================================================================
def corner_delay(w, h, d, h_ant, eps_b, eps_t):
    """(dt_inc, dt_ret, dt) [ns]。w, h, d は配列でもよい"""
    d_top = h_ant + d / math.sqrt(eps_b)
    d_ret = d_top + 2.0 * h / math.sqrt(eps_t)
    x = np.asarray(w) / 2.0
    inc = (np.hypot(d_top, x) - d_top) / C0 * 1e9
    ret = (np.hypot(d_ret, x) - d_ret) / C0 * 1e9
    return inc, ret, inc + ret


# =============================================================================
# 図
# =============================================================================
def save(fig, base: Path):
    base.parent.mkdir(parents=True, exist_ok=True)
    for ext in FORMATS:
        fig.savefig(base.with_suffix("." + ext), dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_map(rows, target, h_ant, eps_b, eps_t, predict: bool, out: Path):
    q = [r for r in rows if r["target"] == target]
    wmax = max(r["width_m"] for r in q) * 1.05
    hmax = max(r["height_m"] for r in q) * 1.05
    ww = np.linspace(0.01, wmax, 300)
    hh = np.linspace(0.01, hmax, 200)
    W, H = np.meshgrid(ww, hh)
    fig, axes = plt.subplots(1, len(DEPTHS_M), figsize=(5.6 * len(DEPTHS_M), 5.6), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, dep in zip(axes, DEPTHS_M):
        dt = corner_delay(W, H, dep, h_ant, eps_b, eps_t)[2]
        if predict:
            ax.contourf(ww, hh, dt, levels=[-1.0, DT_C_NS], colors=["tab:blue"], alpha=0.18)
            ax.contour(ww, hh, dt, levels=[DT_C_NS], colors="k", linewidths=LW_BOUNDARY)
        cs = ax.contour(ww, hh, dt, levels=DELAY_LEVELS_NS, colors=COLOR_DELAY, linewidths=LW_DELAY)
        # 値は高さ LABEL_Y_M（点の行の間）で線の上に書く（線に沿った向き）
        y_lab = LABEL_Y_M[target]
        j = int(np.argmin(np.abs(hh - y_lab)))
        pos = []
        for lev in DELAY_LEVELS_NS:
            k = np.flatnonzero(np.diff(np.sign(dt[j] - lev)) != 0)
            if k.size:
                pos.append((ww[k[0]], y_lab))
        if pos:
            ax.clabel(cs, inline=True, inline_spacing=4, fmt=lambda v: f"{v:g}", manual=pos)
        g = [r for r in q if math.isclose(r["depth_m"], dep)]
        is_bad = lambda r: predict and r["type"] in (1, 2) and r["predicted_type"] != r["type"]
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
    handles = [Line2D([], [], ls="none", marker="s", ms=9, color=TYPE_COLOR[t], label=f"Type {t}") for t in (1, 2, 3)]
    handles.append(Line2D([], [], color=COLOR_DELAY, lw=LW_DELAY, label=r"$\Delta t$ (ns)"))
    if predict:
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
    out = []
    for r in rows:
        if r["face"] != "bottom" or r["group"] == "slab" or r["width_m"] in ("", None):
            continue
        out.append(dict(case_id=r["case_id"], target=r["target"], depth_m=float(r["depth_m"]),
                        height_m=float(r["height_m"]), width_m=float(r["width_m"]), type=int(r["type"])))
    return out


def main():
    adir = ask_path("解析フォルダ", CAMPAIGN_DIR / "analysis" / ANALYSIS_NAME)
    p_csv, p_set = adir / "polarity_results.csv", adir / "analysis_settings.json"
    for p in (p_csv, p_set):
        if not p.exists():
            sys.exit(f"not found: {p}")
    fc = json.loads(p_set.read_text(encoding="utf-8"))["fresnel_constants"]
    h_ant = float(fc["antenna_height_m"])
    eps_b = float(fc["eps_background"])
    eps_t = {k: float(v) for k, v in fc["eps_target"].items()}
    out = adir / "corner_delay"
    out.mkdir(parents=True, exist_ok=True)
    print(f"analysis : {adir}")
    print(f"settings : h_antenna = {h_ant:g} m, eps_b = {eps_b:g}, eps_t = {eps_t}, dt_c = {DT_C_NS:g} ns")

    rows = load_rows(p_csv)
    for r in rows:
        inc, ret, dt = corner_delay(r["width_m"], r["height_m"], r["depth_m"], h_ant, eps_b, eps_t[r["target"]])
        r.update(dt_inc_ns=float(inc), dt_ret_ns=float(ret), dt_ns=float(dt))
        r["predicted_type"] = (2 if dt <= DT_C_NS else 1) if r["target"] == "void" else ""

    # 一致数（空洞。分母は Type 3 を含むケースの総数。Type 3 は予想できないので一致に数えない）
    summary = {}
    for dep in DEPTHS_M:
        g = [r for r in rows if r["target"] == "void" and math.isclose(r["depth_m"], dep)]
        g12 = [r for r in g if r["type"] in (1, 2)]
        g2 = [r for r in g12 if r["type"] == 2]
        summary[f"{dep:g}"] = dict(n_total=len(g), n_type12=len(g12), n_agree=sum(r["predicted_type"] == r["type"] for r in g12),
                                   n_type2=len(g2), n_type2_agree=sum(r["predicted_type"] == 2 for r in g2),
                                   n_type3=sum(r["type"] == 3 for r in g))
        s = summary[f"{dep:g}"]
        print(f"void d = {dep:g} m: agree {s['n_agree']}/{s['n_total']} (Type 2: {s['n_type2_agree']}/{s['n_type2']}), "
              f"Type 3 = {s['n_type3']}")

    plot_map(rows, "void", h_ant, eps_b, eps_t["void"], True, out / "void_delay_map")
    plot_map(rows, "rock", h_ant, eps_b, eps_t["rock"], False, out / "rock_delay_map")

    with open(out / "corner_delay.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["case_id", "target", "depth_m", "height_m", "width_m", "dt_inc_ns", "dt_ret_ns", "dt_ns",
                    "predicted_type", "type"])
        for r in rows:
            w.writerow([r["case_id"], r["target"], f"{r['depth_m']:g}", f"{r['height_m']:g}", f"{r['width_m']:g}",
                        f"{r['dt_inc_ns']:.4f}", f"{r['dt_ret_ns']:.4f}", f"{r['dt_ns']:.4f}", r["predicted_type"],
                        r["type"]])
    meta = dict(script=dict(name=Path(__file__).name, version=VERSION),
                analysis_dir=str(adir), created=datetime.now().astimezone().isoformat(timespec="seconds"),
                model="dt = [sqrt(D_top^2+(w/2)^2)-D_top + sqrt(D_ret^2+(w/2)^2)-D_ret]/c; "
                      "D_top = h_antenna + d/sqrt(eps_b), D_ret = D_top + 2h/sqrt(eps_t)",
                antenna_height_m=h_ant, eps_background=eps_b, eps_target=eps_t, dt_c_ns=DT_C_NS,
                delay_levels_ns=DELAY_LEVELS_NS, void_agreement=summary)
    (out / "corner_delay_summary.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"written: {out}")


if __name__ == "__main__":
    main()