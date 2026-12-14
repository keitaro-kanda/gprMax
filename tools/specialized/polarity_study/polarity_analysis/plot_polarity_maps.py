#!/usr/bin/env python3
"""
plot_polarity_maps.py  --  段階 2: 判定結果のまとめ図
=====================================================

analyze_polarity.py が書いた polarity_results.csv だけを読み、まとめの図を描く（.out は読まない）。
|rho| の閾値を変えて描き直すときは、この段階だけを実行すればよい。

    python plot_polarity_maps.py [解析フォルダ] [--rho-min 0.5] [--no-fresnel] [--formats png pdf]

解析フォルダの既定は analyze_polarity.py の CAMPAIGN_DIR / analysis / ANALYSIS_NAME。

出力（<解析フォルダ>/maps_rho0.50/ のように閾値ごとのフォルダ）
  type_maps/type_map_<対象>_depthXXm.png/.pdf
      パターン（岩片・空洞 x 上端の深さ）ごとの図。左が上面、右が底面。
      横軸 幅 w、縦軸 高さ h、色 Type（1 赤、2 青、3 灰）。
      破線は w = r_F, 2 r_F, 4 r_F（フレネル帯の直径 2 r_F の 0.5, 1, 2 倍）。線の名前は凡例ではなく線の横に書く。
      底面の r_F は高さ h によって変わるので、底面の線は曲線（傾いた線）になる。
  score_maps/score_map_<対象>_depthXXm.png/.pdf          補助図 (a)
      rho に期待される符号を掛けた値（+1 期待どおり、-1 逆）を連続的な色で示す。フレネル帯の線は Type のマップと同じ。
      上面と底面のエコーが重なる Type 3 は灰色（該当がなければ凡例に出さない）、|rho| が閾値未満のマスには点を打つ。
      カラーバーには閾値 ±rho_min の線を引き、score >= rho_min が Type 1、<= -rho_min が Type 2、
      その間（|score| < rho_min）が Type 3 であることを示す。
  score_lines/score_lines_<対象>_depthXXm.png/.pdf        補助図 (c)
      一致度を一度に読むための図。左が上面、右が底面。横軸 幅 w（計算した幅）、縦軸 一致度、
      色 高さ h（viridis、右のカラーバー）。同じ高さの点を線でつなぐ。
      一致度 = ±rho_min に横線を引き、その間（Type 3）を薄い灰色で塗る。
      上面と底面のエコーが重なる Type 3（一致度を計算していない）は描かない。
  fresnel_normalized/fresnel_normalized_<対象>.png/.pdf    補助図 (b)
      横軸 w / 2 r_F。深さ 1, 2, 4 m で共通の高さについて、深さを並べて比べる。
  type_counts.csv   パターン・面ごとの Type 1/2/3 の件数
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import polarity_core as pc   # noqa: E402

try:
    from analyze_polarity import CAMPAIGN_DIR, ANALYSIS_NAME, RHO_MIN
except Exception:                      # pragma: no cover
    CAMPAIGN_DIR, ANALYSIS_NAME, RHO_MIN = Path("."), "ncc_v02", 0.5

import matplotlib                      # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt        # noqa: E402
from matplotlib import patheffects     # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from matplotlib.lines import Line2D    # noqa: E402
from matplotlib.patches import Patch   # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402

import figure_style  # noqa: E402
figure_style.apply()

FACES = ("top", "bottom")
TYPE_COLOR = {1: "#d62728", 2: "#1f77b4", 3: "#9a9a9a"}
TYPE_NAME = {1: "Type 1", 2: "Type 2", 3: "Type 3"}
TYPE_TEXT_COLOR = {1: TYPE_COLOR[1], 2: TYPE_COLOR[2], 3: "0.45"}   # 文字用（Type 3 の灰色は濃くする）
TARGET_NAME = {"rock": "Rock", "void": "Void"}
DEPTH_MARKER = {1.0: "o", 2.0: "s", 4.0: "^"}
FRESNEL_PE = [patheffects.withStroke(linewidth=3.2, foreground="w")]
FRESNEL_TEXT_PE = [patheffects.withStroke(linewidth=3.5, foreground="w")]
FRESNEL_MULTIPLES = (0.5, 1.0, 2.0)                       # w / 2 r_F
FRESNEL_LABEL = {0.5: "$w = r_{\\rm F}$", 1.0: "$w = 2r_{\\rm F}$", 2.0: "$w = 4r_{\\rm F}$"}
FRESNEL_LABEL_FRAC = {0.5: 0.80, 1.0: 0.62, 2.0: 0.44}   # 名前を置く高さ（縦軸の範囲に対する割合）。互い違いにする
FRESNEL_LABEL_OFFSET_PT = 11                              # 名前を線の左側にずらす量
FIXED_TYPE3 = (pc.REASON_OVERLAP, pc.REASON_OUT_OF_RANGE, pc.REASON_NO_SIGNAL)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("analysis_dir", nargs="?", type=Path, default=CAMPAIGN_DIR / "analysis" / ANALYSIS_NAME)
    p.add_argument("--rho-min", type=float, default=RHO_MIN)
    p.add_argument("--no-fresnel", action="store_true", help="w = r_F, 2 r_F, 4 r_F の線を描かない")
    p.add_argument("--formats", nargs="+", default=["png", "pdf"])
    return p.parse_args(argv)


# -----------------------------------------------------------------------------
def load_rows(path: Path) -> List[Dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("depth_m", "height_m", "width_m", "rho_best", "fresnel_diameter_m",
                  "width_over_fresnel_diameter"):
            v = r.get(k, "")
            r[k] = float(v) if v not in ("", None) else None
    return rows


def reclassify(r: Dict, rho_min: float) -> Tuple[int, str]:
    if r["type_reason"] in FIXED_TYPE3:
        return 3, r["type_reason"]
    rho = r["rho_best"]
    if rho is None or not np.isfinite(rho):
        return 3, pc.REASON_NO_SIGNAL
    if abs(rho) < rho_min:
        return 3, pc.REASON_LOW_CORR
    return (1, "") if r["observed_polarity"] == r["expected_polarity"] else (2, "")


def edges_from_centres(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    if v.size == 1:
        return np.array([v[0] * 0.5, v[0] * 1.5])
    mid = 0.5 * (v[1:] + v[:-1])
    return np.r_[v[0] - (mid[0] - v[0]), mid, v[-1] + (v[-1] - mid[-1])]


def fmt_size(v: float) -> str:
    """設定値の表記: 余分な 0 を省き、小数点以下は少なくとも 1 桁（1.0, 0.25, 0.125）"""
    t = f"{v:.3f}".rstrip("0")
    return t + "0" if t.endswith(".") else t


def set_value_ticks(ax, ws, hs) -> None:
    """目盛りを計算の設定値（各マスの中央）に置く"""
    ax.set_xticks(ws)
    ax.set_xticklabels([fmt_size(v) for v in ws], rotation=90)
    ax.set_yticks(hs)
    ax.set_yticklabels([fmt_size(v) for v in hs])
    ax.minorticks_off()


def panel_height(hs) -> float:
    """図の高さ: 高さが 2 通りしかない深さ依存性の図は低くする"""
    return 6.6 if len(hs) > 4 else 4.0


def save(fig, base: Path, formats) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        fig.savefig(base.with_suffix("." + ext), dpi=200, bbox_inches="tight")
    plt.close(fig)


def depth_label(dm: float) -> str:
    return f"depth{int(round(dm)):02d}m"


def grid_of(rows: List[Dict], key: str):
    """(widths, heights, {face: 2D array [h, w]}) を返す"""
    ws = np.array(sorted({r["width_m"] for r in rows}))
    hs = np.array(sorted({r["height_m"] for r in rows}))
    out = {}
    for f in FACES:
        g = np.full((hs.size, ws.size), np.nan)
        for r in rows:
            if r["face"] != f:
                continue
            i = int(np.flatnonzero(np.isclose(hs, r["height_m"]))[0])
            j = int(np.flatnonzero(np.isclose(ws, r["width_m"]))[0])
            g[i, j] = r[key]
        out[f] = g
    return ws, hs, out


def fresnel_diameter(face: str, h: np.ndarray, consts: Dict, target: str, depth: float) -> np.ndarray:
    """フレネル帯の直径 2 r_F（原稿 2.3 節の式）。上面は h によらず一定、底面は h とともに大きくなる"""
    if face == "top":
        d2 = pc.fresnel_diameter_top(antenna_height_m=consts["antenna_height_m"], depth_top_m=depth,
                                     eps_background=consts["eps_background"], wavelength_m=consts["wavelength_m"])
        return np.full_like(h, d2, dtype=float)
    return pc.fresnel_diameter_bottom(h, antenna_height_m=consts["antenna_height_m"], depth_top_m=depth,
                                      eps_background=consts["eps_background"],
                                      eps_target=consts["eps_target"][target],
                                      wavelength_m=consts["wavelength_m"])


def fresnel_lines(ax, face: str, consts: Dict, target: str, depth: float, we, he) -> None:
    """w = r_F, 2 r_F, 4 r_F の破線と、その名前（線の左側、線の傾きに合わせて回す）。
    文字の向きは画面上の傾きで決まるので、図の配置（tight_layout など）を決めた後に呼ぶ"""
    h = np.linspace(he[0], he[-1], 400)
    d2 = fresnel_diameter(face, h, consts, target, depth)
    for k in FRESNEL_MULTIPLES:
        w = k * d2
        m = (w >= we[0]) & (w <= we[-1])
        if not m.any():
            continue
        ax.plot(w[m], h[m], color="k", ls="--", lw=1.5, path_effects=FRESNEL_PE)
        # 名前の位置: 縦軸の FRESNEL_LABEL_FRAC の高さ。そこで線が図の外なら、図の中にある部分の中央
        hy = he[0] + FRESNEL_LABEL_FRAC[k] * (he[-1] - he[0])
        i = int(np.argmin(np.abs(h - hy)))
        if not m[i]:
            idx = np.flatnonzero(m)
            i = int(idx[idx.size // 2])
        j0, j1 = max(i - 5, 0), min(i + 5, h.size - 1)
        p0 = ax.transData.transform((w[j0], h[j0]))
        p1 = ax.transData.transform((w[j1], h[j1]))
        ang = float(np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0])))
        if ang > 90:
            ang -= 180
        elif ang < -90:
            ang += 180
        th = np.radians(ang)
        off = FRESNEL_LABEL_OFFSET_PT
        ax.annotate(FRESNEL_LABEL[k], xy=(w[i], h[i]), xytext=(-off * np.sin(th), off * np.cos(th)),
                    textcoords="offset points", rotation=ang, rotation_mode="anchor",
                    ha="center", va="center", path_effects=FRESNEL_TEXT_PE, zorder=5)


# -----------------------------------------------------------------------------
def type_map(rows, target, depth, consts, out: Path, fresnel: bool, formats, rho_min):
    ws, hs, g = grid_of(rows, "type_new")
    we, he = edges_from_centres(ws), edges_from_centres(hs)
    cmap = ListedColormap([TYPE_COLOR[1], TYPE_COLOR[2], TYPE_COLOR[3]])
    cmap.set_bad("white")
    norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5], cmap.N)
    fig, axes = plt.subplots(1, 2, figsize=(13, panel_height(hs)), sharey=True)
    for ax, f in zip(axes, FACES):
        ax.pcolormesh(we, he, np.ma.masked_invalid(g[f]), cmap=cmap, norm=norm,
                      edgecolors="w", linewidth=0.4)
        ax.set_xlim(we[0], we[-1])
        ax.set_ylim(he[0], he[-1])
        ax.set_xlabel("Width w (m)")
        set_value_ticks(ax, ws, hs)
        ax.set_title(f"{TARGET_NAME[target]} {f}, d = {depth:g} m")
        if np.isnan(g[f]).any():
            ii, jj = np.nonzero(np.isnan(g[f]))
            for i, j in zip(ii, jj):
                ax.text(ws[j], hs[i], "n/a", ha="center", va="center", color="0.4")
    axes[0].set_ylabel("Height h (m)")
    handles = [Patch(color=TYPE_COLOR[k], label=TYPE_NAME[k]) for k in (1, 2, 3)]
    fig.tight_layout(rect=(0, 0.55 / fig.get_figheight(), 1, 1))
    if fresnel:                                  # 配置を決めた後に描く（文字の向きのため）
        for ax, f in zip(axes, FACES):
            fresnel_lines(ax, f, consts, target, depth, we, he)
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    save(fig, out, formats)


def score_map(rows, target, depth, consts, out: Path, fresnel: bool, formats, rho_min, transmitted):
    for r in rows:
        sgn = 1.0 if r["expected_polarity"] == transmitted else -1.0
        rho = r["rho_best"]
        r["score"] = np.nan if (r["type_reason"] in FIXED_TYPE3 or rho is None) else sgn * rho
        r["fixed3"] = 1.0 if r["type_reason"] in FIXED_TYPE3 else 0.0
    ws, hs, g = grid_of(rows, "score")
    _, _, fx = grid_of(rows, "fixed3")
    we, he = edges_from_centres(ws), edges_from_centres(hs)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#9a9a9a")
    H = panel_height(hs)
    fig, axes = plt.subplots(1, 2, figsize=(14, H), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.835, bottom=1.45 / H, top=1 - 0.5 / H, wspace=0.06)
    for ax, f in zip(axes, FACES):
        pm = ax.pcolormesh(we, he, np.ma.masked_invalid(g[f]), cmap=cmap, vmin=-1, vmax=1,
                           edgecolors="w", linewidth=0.4)
        low = np.abs(g[f]) < rho_min
        ii, jj = np.nonzero(low & np.isfinite(g[f]))
        ax.plot(ws[jj], hs[ii], "k.", ms=6)
        ii, jj = np.nonzero(np.isnan(g[f]) & (fx[f] != 1.0))
        for i, j in zip(ii, jj):
            ax.text(ws[j], hs[i], "n/a", ha="center", va="center", color="w")
        ax.set_xlim(we[0], we[-1])
        ax.set_ylim(he[0], he[-1])
        ax.set_xlabel("Width w (m)")
        set_value_ticks(ax, ws, hs)
        ax.set_title(f"{TARGET_NAME[target]} {f}, d = {depth:g} m")
    axes[0].set_ylabel("Height h (m)")
    cax = fig.add_axes([0.875, 1.45 / H, 0.015, 1 - 1.95 / H])
    cb = fig.colorbar(pm, cax=cax)
    cb.set_label("Agreement score")
    type_colorbar(cb, rho_min)
    if fresnel:                                  # 配置は subplots_adjust で決まっている
        for ax, f in zip(axes, FACES):
            fresnel_lines(ax, f, consts, target, depth, we, he)
    handles = []
    if any(r["fixed3"] == 1.0 for r in rows):
        handles.append(Patch(color="#9a9a9a", label="Overlap (Type 3)"))
    handles.append(Line2D([], [], color="k", marker=".", ls="", label=f"$|\\rho|$ < {rho_min:g}"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.47, 0.0))
    save(fig, out, formats)


def type_colorbar(cb, rho_min: float) -> None:
    """カラーバーに Type の境界（score = ±rho_min）の線と、各区間の Type 名を示す。
    数値の目盛り（-1, -rho_min, rho_min, 1）はカラーバーの左、Type 名は右（区間の中央、目盛り線なし、Type の色）。
    左右に分けるのは、高さの少ない図や閾値が大きいときに数値と Type 名が重ならないようにするため"""
    ax = cb.ax
    for v in (-rho_min, rho_min):
        ax.axhline(v, color="k", lw=1.5)
    ax.set_yticks([-1.0, -rho_min, rho_min, 1.0])
    ax.set_yticklabels([f"{v:g}" for v in (-1.0, -rho_min, rho_min, 1.0)])
    mids = [(-1.0 - rho_min) / 2, 0.0, (1.0 + rho_min) / 2]
    ax.set_yticks(mids, minor=True)
    ax.set_yticklabels([TYPE_NAME[2], TYPE_NAME[3], TYPE_NAME[1]], minor=True)
    ax.tick_params(axis="y", which="major", left=True, labelleft=True, right=False, labelright=False)
    ax.tick_params(axis="y", which="minor", left=False, labelleft=False, right=False, labelright=True,
                   length=0, pad=6)
    for lab, k in zip(ax.yaxis.get_minorticklabels(), (2, 3, 1)):
        lab.set_color(TYPE_TEXT_COLOR[k])


def score_lines(rows, target, depth, out: Path, formats, rho_min, transmitted):
    """横軸 幅、縦軸 一致度、色 高さ。同じ高さの点を線でつなぐ（左 上面、右 底面）"""
    ws = np.array(sorted({r["width_m"] for r in rows}))
    hs = np.array(sorted({r["height_m"] for r in rows}))
    # 高さごとの色（viridis を高さの数で等分。高さの間隔が不均一でも色の差を等しくする）
    colors = plt.get_cmap("viridis")(np.linspace(0, 1, hs.size)) if hs.size > 1 else plt.get_cmap("viridis")([0.5])
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.0), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.77, bottom=0.2, top=0.92, wspace=0.06)
    for ax, f in zip(axes, FACES):
        ax.axhspan(-rho_min, rho_min, color="0.9", lw=0, zorder=0)
        for v in (-rho_min, rho_min):
            ax.axhline(v, color="k", lw=1.0, zorder=1)
        for h, c in zip(hs, colors):
            sel = sorted((r for r in rows if r["face"] == f and np.isclose(r["height_m"], h)
                          and r["type_reason"] not in FIXED_TYPE3 and r["rho_best"] is not None),
                         key=lambda r: r["width_m"])
            if not sel:
                continue
            x = [r["width_m"] for r in sel]
            y = [(1.0 if r["expected_polarity"] == transmitted else -1.0) * r["rho_best"] for r in sel]
            ax.plot(x, y, "-o", color=c, lw=1.2, ms=5, zorder=2)
        pad = 0.5 * (ws[1] - ws[0]) if ws.size > 1 else 0.1
        ax.set_xlim(ws[0] - pad, ws[-1] + pad)
        ax.set_xticks(ws)
        ax.set_xticklabels([fmt_size(v) for v in ws], rotation=90)
        ax.minorticks_off()
        ax.set_ylim(-1.05, 1.05)
        ax.set_xlabel("Width w (m)")
        ax.set_title(f"{TARGET_NAME[target]} {f}, d = {depth:g} m")
    axes[0].set_ylabel("Agreement score")
    # Type の名前（右パネルの右の外）
    tr = axes[1].get_yaxis_transform()
    for y, k in (((1 + rho_min) / 2, 1), (0.0, 3), (-(1 + rho_min) / 2, 2)):
        axes[1].text(1.02, y, TYPE_NAME[k], transform=tr, color=TYPE_TEXT_COLOR[k], va="center", ha="left")
    # 高さのカラーバー（高さごとに 1 色。目盛りは計算した高さ）
    cax = fig.add_axes([0.88, 0.2, 0.015, 0.72])
    cmap = ListedColormap(colors)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=BoundaryNorm(np.arange(hs.size + 1) - 0.5, hs.size))
    cb = fig.colorbar(sm, cax=cax, ticks=np.arange(hs.size))
    cb.ax.set_yticklabels([fmt_size(v) for v in hs])
    cb.ax.minorticks_off()
    cb.set_label("Height h (m)")
    save(fig, out, formats)


def fresnel_normalized(rows_t, target, out: Path, formats, rho_min):
    """深さ 1, 2, 4 m で共通の高さについて、横軸 w / 2 r_F で比べる"""
    depths = sorted({r["depth_m"] for r in rows_t})
    common = None
    for dm in depths:
        hs = {round(r["height_m"], 6) for r in rows_t if r["depth_m"] == dm}
        common = hs if common is None else common & hs
    common = sorted(common or [])
    if not common or len(depths) < 2:
        print(f"  {target}: no common heights across depths; skipped the normalized figure")
        return
    lines = [(h, dm) for h in common for dm in depths]
    fig, axes = plt.subplots(1, 2, figsize=(14, 0.55 * len(lines) + 2.6), sharey=True)
    for ax, f in zip(axes, FACES):
        for k, (h, dm) in enumerate(lines):
            sel = [r for r in rows_t if r["face"] == f and r["depth_m"] == dm
                   and np.isclose(r["height_m"], h)]
            sel.sort(key=lambda r: r["width_m"])
            x = np.array([r["width_over_fresnel_diameter"] for r in sel])
            ty = [r["type_new"] for r in sel]
            ax.plot(x, np.full(x.size, k), color="0.8", lw=0.8, zorder=1)
            ax.scatter(x, np.full(x.size, k), c=[TYPE_COLOR[t] for t in ty],
                       marker=DEPTH_MARKER.get(dm, "o"), s=70, edgecolors="k", linewidths=0.4, zorder=2)
        ax.axvline(1.0, color="k", ls="--", lw=0.9)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1, 2, 5, 10]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("$w / 2r_{\\rm F}$")
        ax.set_title(f"{TARGET_NAME[target]} {f}")
        for k in range(1, len(common)):
            ax.axhline(k * len(depths) - 0.5, color="0.6", lw=0.6)
    axes[0].set_yticks(range(len(lines)))
    axes[0].set_yticklabels([f"h = {h:.2f} m, d = {dm:g} m" for h, dm in lines])
    axes[0].set_ylim(len(lines) - 0.5, -0.5)
    handles = [Patch(color=TYPE_COLOR[k], label=TYPE_NAME[k]) for k in (1, 2, 3)]
    handles += [Line2D([], [], color="w", marker=DEPTH_MARKER.get(dm, "o"), markeredgecolor="k",
                       markerfacecolor="0.7", ls="", label=f"d = {dm:g} m") for dm in depths]
    handles.append(Line2D([], [], color="k", ls="--", label="$w = 2r_{\\rm F}$"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 1.0 / fig.get_figheight(), 1, 1))
    save(fig, out, formats)


# -----------------------------------------------------------------------------
def main(argv=None) -> int:
    a = parse_args(argv)
    ad = a.analysis_dir.resolve()
    p_csv = ad / "polarity_results.csv"
    if not p_csv.exists():
        print(f"{p_csv} not found. Run analyze_polarity.py first.")
        return 1
    settings = json.loads((ad / "analysis_settings.json").read_text(encoding="utf-8"))
    consts = settings["fresnel_constants"]
    transmitted = settings["transmitted_waveform"]["polarity"]
    rows = load_rows(p_csv)
    for r in rows:
        r["type_new"], r["reason_new"] = reclassify(r, a.rho_min)

    out = ad / f"maps_rho{a.rho_min:.2f}"
    main_rows = [r for r in rows if r["group"] in ("nominal", "depth")]
    pats = sorted({(r["target"], r["depth_m"]) for r in main_rows},
                  key=lambda p: (["rock", "void"].index(p[0]) if p[0] in ("rock", "void") else 9, p[1]))
    print(f"analysis : {ad}")
    print(f"threshold: |rho| >= {a.rho_min:g}   output: {out}")
    counts = []
    for k, (tg, dm) in enumerate(pats, 1):
        sel = [dict(r) for r in main_rows if r["target"] == tg and r["depth_m"] == dm]
        tag = f"{tg}_{depth_label(dm)}"
        type_map(sel, tg, dm, consts, out / "type_maps" / f"type_map_{tag}", not a.no_fresnel,
                 a.formats, a.rho_min)
        score_map(sel, tg, dm, consts, out / "score_maps" / f"score_map_{tag}", not a.no_fresnel,
                  a.formats, a.rho_min, transmitted)
        score_lines(sel, tg, dm, out / "score_lines" / f"score_lines_{tag}", a.formats, a.rho_min, transmitted)
        for f in FACES:
            ty = [r["type_new"] for r in sel if r["face"] == f]
            rs = [r["reason_new"] for r in sel if r["face"] == f]
            counts.append(dict(pattern=f"{tg}/{depth_label(dm)}", face=f, n=len(ty),
                               type1=ty.count(1), type2=ty.count(2), type3=ty.count(3),
                               type3_overlap=rs.count(pc.REASON_OVERLAP),
                               type3_low_corr=rs.count(pc.REASON_LOW_CORR)))
        print(f"[{k}/{len(pats)}] maps for {tag}")
    for tg in sorted({p[0] for p in pats}):
        fresnel_normalized([r for r in main_rows if r["target"] == tg], tg,
                           out / "fresnel_normalized" / f"fresnel_normalized_{tg}", a.formats, a.rho_min)
        print(f"      normalized-width figure for {tg}")

    slab = [r for r in rows if r["group"] == "slab"]
    for r in slab:
        counts.append(dict(pattern=r["pattern"], face=r["face"], n=1,
                           type1=int(r["type_new"] == 1), type2=int(r["type_new"] == 2),
                           type3=int(r["type_new"] == 3),
                           type3_overlap=int(r["reason_new"] == pc.REASON_OVERLAP),
                           type3_low_corr=int(r["reason_new"] == pc.REASON_LOW_CORR)))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "type_counts.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(counts[0].keys()) if counts else ["pattern"])
        w.writeheader()
        w.writerows(counts)
    print("\npattern            face     n   T1   T2   T3 (overlap, low_corr)")
    for c in counts:
        print(f"{c['pattern']:18s} {c['face']:6s} {c['n']:4d} {c['type1']:4d} {c['type2']:4d} {c['type3']:4d}"
              f" ({c['type3_overlap']}, {c['type3_low_corr']})")
    print(f"\nfigures: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())