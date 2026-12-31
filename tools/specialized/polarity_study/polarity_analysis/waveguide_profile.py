#!/usr/bin/env python3
"""
waveguide_profile.py  --  反射体の中を下向きに進む波の横方向の分布（考察：導波路の検証 (d)）
==========================================================================================

幅の狭い岩塊が誘電体の平板導波路として働くなら、岩塊の中を下向きに進む波の横方向の分布は、
岩塊の中で cos 型、側面の外で指数関数的に減る形（しみ出し）になる。gprMax の #snapshot の出力から
この分布を求め、平板導波路の基本モードの形と比べる。1 回の実行で 1 ケースを解析する。

    python waveguide_profile.py

実行すると、次の項目を順に尋ねる（[ ] の中が既定値。Enter だけで既定値）。
  geometry.vti のパス      対象ケースの <case_id>_geometry.vti
  スナップショットの時間間隔  snapshot<n>.vti の時刻を n × (時間間隔) とする（k_plot_snapshot.py と同じ）
  アンテナの x、地表の y    ケース JSON（なければ .in と geometry.vti）から求めた値を表示する
スナップショットは geometry.vti と同じフォルダの *_snaps フォルダから読む（1 つでなければ尋ねる）。

解析
  1. geometry.vti の材料から、地表より下にある反射体（ケース JSON の materials.target.gprmax_name、既定 rock）の
     左右の側面と上面・底面を求める。
  2. 反射体の上面からの深さが高さの DEPTH_FRACTIONS（25、50、75%）の 3 つの深さで、
     横方向に「側面の外側 MARGIN_M まで」の Ez の時系列をスナップショットから作る。
  3. 時系列を UPSAMPLE 倍に補間し、ヒルベルト変換で包絡線を求める。
     下向きの波がその深さに届く時刻 t_d の前後 GATE_NS の間で包絡線の最大値をとり、中央の値で規格化する。
       t_d = delta_t + (h_antenna + d_top √eps_b + (z - d_top) √eps_t) / c
     横のレゴリスを先に通り過ぎた波と、底面で反射して戻る波を、この時間帯で除く。
     レゴリスを通り過ぎた波の到達時刻が時間帯に入る深さでは、ターミナルと profile_summary.json に注意を出す。
  4. 平板導波路の基本モード（電場が側面に平行、TE0。周波数 FREQ_HZ）の形と比べる。
       中：cos(k_x x)、外：cos(k_x w/2) exp(-gamma (|x| - w/2))
     k_x tan(k_x w / 2) = gamma、k_x^2 = k_t^2 - beta^2、gamma^2 = beta^2 - k_b^2
     側面の外（側面から FIT_DECAY_LENGTHS / gamma まで）の包絡線の対数を直線で当てはめ、減って 1/e になる距離を
     左右それぞれで求め、モデルの 1/gamma と比べる。
     反射体の誘電率が周囲より低い（空洞）場合は導波路にならないので、モデルは描かない。

誘電率はケース JSON（materials.background / target の eps_r）から読む。無ければ冒頭の定数を使う。
delta_t（計算開始から送信波形の主ピークが波源を出るまでの時間）は冒頭の定数 DELTA_T_NS。

出力（<geometry.vti のフォルダ>/waveguide_profile/）
  profile.png/.pdf          深さごとの列。上段：t_d に一番近いスナップショット（Ez を各パネルの最大値で規格化。
                            blue-white-red、黒の細線が反射体の輪郭、黒の破線が分布をとった深さ）。
                            下段：横方向の分布（黒の実線がシミュレーション、red の破線が平板導波路の基本モード、
                            dark gray の帯が反射体）。上下の横軸は反射体の中心からの水平距離で共通
  profile_75.png/.pdf       深さ SINGLE_FRACTION（75%）だけの図（原稿用）。左：スナップショット、右：横方向の分布。
                            描き方は profile と同じ。図全体の大きさ（SINGLE_FIG_IN）と、分布のパネル・カラーバーの
                            位置と大きさは全てのケースで同じ。スナップショットの高さは SINGLE_H_IN で、幅は縦横の
                            縮尺が同じになるように決め（最大 SINGLE_SNAP_W_MAX_IN）、余りは左の余白にする。凡例は右の外
  profiles.csv              深さ、アンテナからの水平距離、規格化した包絡線の最大値、モデルの値
  profile_summary.json      ケース、寸法、誘電率、周波数、深さごとの時間帯、当てはめた減衰の距離とモデルの 1/gamma

図にはグリッド線と補助目盛りを描く（figure_style.py）。スナップショットのパネルはグリッド線なし。
"""
from __future__ import annotations

import csv
import glob
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ask_input import ask_float, ask_path           # noqa: E402
from plot_model_geometry import case_json_for, read_vti   # noqa: E402

import figure_style  # noqa: E402
figure_style.apply()
import matplotlib.pyplot as plt        # noqa: E402
from scipy.optimize import brentq      # noqa: E402
from scipy.signal import hilbert, resample   # noqa: E402

VERSION = "1.3.1"
# =============================================================================
# 設定
# =============================================================================
DEPTH_FRACTIONS = [0.25, 0.50, 0.75]   # 反射体の上面からの深さ（高さに対する割合）
MARGIN_M = 0.5                          # 側面の外側に見る範囲 [m]
GATE_NS = 1.5                           # 下向きの波の到達時刻の前後に見る時間 [ns]（判定の時間窓 T_w と同じ）
SNAP_MARGIN_Y_M = 0.3                   # スナップショットの図で、反射体の上面の上と底面の下に描く範囲 [m]
SINGLE_FRACTION = 0.75                  # 1 つの深さだけの図に使う深さ（DEPTH_FRACTIONS の中の値）
SINGLE_H_IN = 4.2                       # 同じ図の、スナップショットと分布のパネルの高さ [in]（全てのケースで共通）
SINGLE_PROFILE_W_IN = 4.5               # 同じ図の、分布のパネルの幅 [in]
SINGLE_SNAP_W_MAX_IN = 7.8              # 同じ図の、スナップショットの幅の最大 [in]（幅 2.4 m・高さ 1.25 m で 7.7 in）
SINGLE_FIG_IN = (18.9, 5.7)             # 同じ図の、全体の大きさ（幅、高さ）[in]（全てのケースで共通）
PAD_NS = 4.0                            # 包絡線を求める時系列の、時間帯の前後の余白 [ns]
UPSAMPLE = 10                           # 時系列の補間の倍率
FREQ_HZ = 490e6                         # モデルの周波数（送信波形のスペクトルのピーク）
FIT_DECAY_LENGTHS = 3.0                 # 側面の外の当てはめ範囲（モデルの 1/gamma の何倍まで）
DELTA_T_NS = 2.68                       # 計算開始から送信波形の主ピークが波源を出るまでの時間 [ns]
EPS_BACKGROUND, EPS_TARGET = 3.0, 6.0   # ケース JSON が無いときの比誘電率
TARGET_NAME = "rock"                    # ケース JSON が無いときの反射体の材料名
EZ_FIELD = "E-field"
FORMATS = ["png", "pdf"]
C0 = 299792458.0
DEPTH_COLORS = ["tab:blue", "tab:green", "tab:purple"]


# =============================================================================
# 読み込み
# =============================================================================
class Snapshot:
    """gprMax の #snapshot の .vti（appended raw）。Ez を必要な行だけ memmap で読む"""

    def __init__(self, path: Path):
        with open(path, "rb") as fh:
            head = fh.read(4096)
        i_app = head.index(b"<AppendedData")
        header = head[:i_app].decode("utf-8", errors="replace")
        ext = [int(v) for v in re.search(r'WholeExtent="([^"]+)"', header).group(1).split()]
        self.nx, self.ny, self.nz = ext[1] - ext[0], ext[3] - ext[2], max(ext[5] - ext[4], 1)
        self.spacing = [float(v) for v in re.search(r'Spacing="([^"]+)"', header).group(1).split()]
        self.origin = [float(v) for v in re.search(r'Origin="([^"]+)"', header).group(1).split()]
        ht = re.search(r'header_type="([^"]+)"', header)
        self.hbytes = 8 if (ht and ht.group(1) == "UInt64") else 4
        m = re.search(r'<DataArray type="Float32" Name="' + EZ_FIELD
                      + r'" NumberOfComponents="(\d+)" format="appended" offset="(\d+)"', header)
        if m is None:
            raise KeyError(f"{EZ_FIELD} not found in {path}")
        self.ncomp, off = int(m.group(1)), int(m.group(2))
        self.start = head.index(b"_", i_app) + 1 + off + self.hbytes
        self.path = path

    def x(self):
        return self.origin[0] + (np.arange(self.nx) + 0.5) * self.spacing[0]

    def y(self):
        return self.origin[1] + (np.arange(self.ny) + 0.5) * self.spacing[1]

    def ez_rows(self, rows, cols):
        a = np.memmap(self.path, dtype="<f4", mode="r", offset=self.start,
                      shape=(self.nz, self.ny, self.nx, self.ncomp))
        return np.array(a[0][np.ix_(rows, cols)][..., self.ncomp - 1], dtype=float)


def snap_number(p: Path) -> int:
    return int(re.sub(r"\D", "", p.stem.replace("snapshot", "")) or -1)


def detect_antenna_x(folder: Path):
    for p in sorted(folder.glob("*.in")):
        for line in p.read_text(errors="replace").splitlines():
            if line.strip().startswith("#hertzian_dipole:"):
                return float(line.split(":", 1)[1].split()[1])
    return None


def target_box(geo, target_name, y_surface):
    """地表より下にある反射体のセルの範囲 (x_left, x_right, y_bottom, y_top)（計算領域の座標、セルの外縁）"""
    ids = [k for k, n in geo["names"].items() if re.sub(r"\{[^}]*\}$", "", n) == target_name]
    if not ids:
        raise RuntimeError(f"material '{target_name}' not found in geometry.vti")
    mat, dx = geo["material"], geo["dx"]
    x0, y0 = geo["origin"][0], geo["origin"][1]
    yc = y0 + (np.arange(mat.shape[1]) + 0.5) * dx
    mask = np.isin(mat, ids) & (yc < y_surface)[None, :]
    if not mask.any():
        raise RuntimeError(f"no '{target_name}' cells below the surface")
    ii, jj = np.nonzero(mask)
    return x0 + ii.min() * dx, x0 + (ii.max() + 1) * dx, y0 + jj.min() * dx, y0 + (jj.max() + 1) * dx


# =============================================================================
# モデル
# =============================================================================
def slab_mode(w, f, eps_t, eps_b):
    """平板導波路の基本モード（TE0）の (k_x, gamma)。導波路にならなければ None"""
    if eps_t <= eps_b:
        return None
    k0 = 2 * math.pi * f / C0
    kt, kb = k0 * math.sqrt(eps_t), k0 * math.sqrt(eps_b)
    v = (w / 2) * math.sqrt(kt ** 2 - kb ** 2)
    u = brentq(lambda u: u * math.tan(u) - math.sqrt(max(v ** 2 - u ** 2, 0.0)), 1e-12,
               min(v, math.pi / 2 - 1e-9))
    kx = u / (w / 2)
    beta = math.sqrt(kt ** 2 - kx ** 2)
    return kx, math.sqrt(beta ** 2 - kb ** 2)


def mode_shape(xr, w, kx, gamma):
    """中央を 1 とした基本モードの振幅（xr は反射体の中心からの水平距離）"""
    a = np.abs(xr)
    return np.where(a <= w / 2, np.cos(kx * a), math.cos(kx * w / 2) * np.exp(-gamma * (a - w / 2)))


def fit_decay(xr, amp, w, length):
    """側面の外（|x| - w/2 が 0 より大きく length 以下）で ln(amp) を直線で当てはめた、1/e の距離 [m]（左右）"""
    out = {}
    for side, sgn in (("left", -1), ("right", 1)):
        d = sgn * xr - w / 2
        m = (d > 0) & (d <= length) & (amp > 0)
        if m.sum() < 3:
            out[side] = None
            continue
        slope = np.polyfit(d[m], np.log(amp[m]), 1)[0]
        out[side] = float(-1.0 / slope) if slope < 0 else None
    return out


# =============================================================================
# 図（1 つの深さだけ）
# =============================================================================
def plot_single(r, w, h, d_top, ext, xm, mode, label_target, out: Path):
    """1 つの深さだけの図。左：スナップショット、右：横方向の分布。描き方は profile と同じ。
    図全体の大きさ（SINGLE_FIG_IN）と、分布のパネル・カラーバーの位置と大きさは全てのケースで同じにする。
    スナップショットは高さを SINGLE_H_IN に固定し、幅を縦横比から決めて、カラーバーの左に寄せる（余りは左の余白）"""
    from matplotlib.patches import Rectangle
    fw, fh = SINGLE_FIG_IN
    left, bottom = 1.1, 0.9                                          # 余白 [in]
    x_cb = left + SINGLE_SNAP_W_MAX_IN + 0.15                        # カラーバーの左端
    x_prof = x_cb + 0.2 + 2.1                                        # 分布のパネルの左端
    w_snap = SINGLE_H_IN * (ext[1] - ext[0]) / (ext[2] - ext[3])     # 縦横の縮尺を同じにする
    if w_snap > SINGLE_SNAP_W_MAX_IN:
        print(f"note: the snapshot needs {w_snap:.1f} in, wider than SINGLE_SNAP_W_MAX_IN = {SINGLE_SNAP_W_MAX_IN:g} in; "
              f"it is compressed horizontally")
        w_snap = SINGLE_SNAP_W_MAX_IN
    fig = plt.figure(figsize=(fw, fh))

    def panel(x, width):
        return fig.add_axes([x / fw, bottom / fh, width / fw, SINGLE_H_IN / fh])

    a0, cax, a1 = panel(x_cb - 0.15 - w_snap, w_snap), panel(x_cb, 0.2), panel(x_prof, SINGLE_PROFILE_W_IN)
    vmax = float(np.abs(r["img"]).max()) or 1.0
    im = a0.imshow(r["img"][::-1] / vmax, extent=ext, cmap="bwr", vmin=-1, vmax=1, origin="upper",
                   interpolation="nearest", aspect="auto")
    a0.add_patch(Rectangle((-w / 2, d_top), w, h, fill=False, edgecolor="k", lw=1.0))
    a0.axhline(r["info"]["depth_m"], color="k", ls="--", lw=1.4)
    a0.grid(False)
    a0.set_title(f"Depth {r['info']['depth_m']:.2f} m ({r['info']['fraction']:.0%}), t = {r['t_snap']:g} ns")
    a0.set_xlabel("Distance from target center (m)")
    a0.set_ylabel("Depth (m)")
    fig.colorbar(im, cax=cax, label="Normalized Ez")
    cax.grid(False)
    a1.axvspan(-w / 2, w / 2, color="0.3", alpha=0.15, lw=0, label=label_target)
    a1.plot(r["x"], r["amp"], color="k", lw=1.6, label="Simulation")
    if mode:
        a1.plot(xm, mode_shape(xm, w, *mode), color="r", ls="--", lw=1.6, label="Fundamental mode")
    a1.set_xlim(ext[0], ext[1])
    a1.set_ylim(0, 1.3)
    a1.set_xlabel("Distance from target center (m)")
    a1.set_ylabel("Normalized envelope")
    a1.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
    for ext_ in FORMATS:
        fig.savefig(out.with_suffix("." + ext_), dpi=200)            # 大きさを保つため、余白を切り詰めない
    plt.close(fig)


# =============================================================================
# main
# =============================================================================
def main():
    gpath = ask_path("geometry.vti のパス", Path(""))
    if not gpath.is_file():
        print(f"not found: {gpath}")
        return 1
    folder = gpath.parent
    dt_ns = ask_float("スナップショットの時間間隔 [ns]", 0.5)

    geo = read_vti(gpath)
    d = case_json_for(gpath)
    if d:
        x_ant0, y_surf0 = d["antenna"]["x_m"], d["model"]["surface_y_m"]
        h_ant = d["antenna"]["height_m"]
        eps_b = float(d["materials"]["background"]["eps_r"])
        eps_t = float(d["materials"]["target"]["eps_r"])
        tname = d["materials"]["target"]["gprmax_name"]
        case_id = d["case_id"]
        print(f"case     : {case_id} (from the case JSON)")
    else:
        x_ant0 = detect_antenna_x(folder) or geo["origin"][0] + geo["material"].shape[0] * geo["dx"] / 2
        y_surf0, h_ant = float("nan"), float("nan")
        eps_b, eps_t, tname, case_id = EPS_BACKGROUND, EPS_TARGET, TARGET_NAME, gpath.stem
        print("case     : no case JSON; using the constants at the top of this script")
    x_ant = ask_float("アンテナの x（計算領域の座標）[m]", float(x_ant0))
    y_surf = ask_float("地表の y（計算領域の座標）[m]", float(y_surf0))
    if not math.isfinite(h_ant):
        h_ant = ask_float("アンテナの地表からの高さ [m]", 0.3)

    xl, xr_, yb, yt = target_box(geo, tname, y_surf)
    w, h, d_top = xr_ - xl, yt - yb, y_surf - yt
    xc = 0.5 * (xl + xr_)
    print(f"target   : {tname}, w = {w:.3f} m, h = {h:.3f} m, top depth = {d_top:.3f} m, "
          f"centre at {xc - x_ant:+.3f} m from the antenna; eps_t = {eps_t:g}, eps_b = {eps_b:g}")

    snap_dirs = sorted(p for p in folder.iterdir() if p.is_dir() and p.name.endswith("_snaps"))
    snap_dir = snap_dirs[0] if len(snap_dirs) == 1 else ask_path("スナップショットのフォルダ", folder)
    snaps = sorted((Path(p) for p in glob.glob(str(snap_dir / "snapshot*.vti"))), key=snap_number)
    if not snaps:
        print(f"no snapshot*.vti in {snap_dir}")
        return 1
    times = np.array([snap_number(p) * dt_ns for p in snaps])
    s0 = Snapshot(snaps[0])
    sx, sy = s0.x(), s0.y()
    cols = np.flatnonzero(np.abs(sx - xc) <= w / 2 + MARGIN_M)
    xrel = sx[cols] - xc
    snap_rows = np.flatnonzero((sy >= yb - SNAP_MARGIN_Y_M) & (sy <= yt + SNAP_MARGIN_Y_M))   # スナップショットの図の行
    print(f"snapshots: {len(snaps)} files in {snap_dir.name}, {times[0]:g}-{times[-1]:g} ns, "
          f"spacing {s0.spacing[0]*100:g} cm")

    mode = slab_mode(w, FREQ_HZ, eps_t, eps_b)
    if mode:
        kx, gamma = mode
        print(f"model    : TE0 at {FREQ_HZ*1e-6:.0f} MHz, k_x = {kx:.3f} 1/m, 1/gamma = {100/gamma:.2f} cm")
    else:
        print("model    : eps_t <= eps_b, no guided mode (model not drawn)")

    out = folder / "waveguide_profile"
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for frac in DEPTH_FRACTIONS:
        z = d_top + frac * h                                        # 地表からの深さ
        row = int(np.argmin(np.abs((y_surf - sy) - z)))
        z = float(y_surf - sy[row])
        t_d = DELTA_T_NS + (h_ant + d_top * math.sqrt(eps_b) + (z - d_top) * math.sqrt(eps_t)) / C0 * 1e9
        t_reg = DELTA_T_NS + (h_ant + z * math.sqrt(eps_b)) / C0 * 1e9      # 横のレゴリスを通る波
        sel = np.flatnonzero((times >= t_d - GATE_NS - PAD_NS) & (times <= t_d + GATE_NS + PAD_NS))
        if sel.size < 4:
            print(f"  depth {z:.3f} m: too few snapshots around t_d = {t_d:.2f} ns (skipped)")
            continue
        series = np.stack([Snapshot(snaps[k]).ez_rows([row], cols)[0] for k in sel])   # [t, x]
        n_up = series.shape[0] * UPSAMPLE
        fine = resample(series, n_up, axis=0)
        tf = times[sel[0]] + np.arange(n_up) * dt_ns / UPSAMPLE
        env = np.abs(hilbert(fine, axis=0))
        g = (tf >= t_d - GATE_NS) & (tf <= t_d + GATE_NS)
        amp = env[g].max(axis=0)
        amp = amp / amp[int(np.argmin(np.abs(xrel)))]
        reg_in_gate = abs(t_reg - t_d) <= GATE_NS
        info = dict(fraction=frac, depth_m=z, t_down_ns=t_d, gate_ns=[t_d - GATE_NS, t_d + GATE_NS],
                    t_regolith_ns=t_reg, regolith_wave_in_gate=bool(reg_in_gate),
                    snapshots_used=[snaps[k].name for k in sel])
        if mode:
            info["fitted_decay_length_cm"] = {k: (None if v is None else v * 100)
                                              for k, v in fit_decay(xrel, amp, w, FIT_DECAY_LENGTHS / gamma).items()}
            info["model_decay_length_cm"] = 100 / gamma
            info["model_amplitude_at_side"] = math.cos(kx * w / 2)
        k_snap = int(np.argmin(np.abs(times - t_d)))               # t_d に一番近いスナップショット
        img = Snapshot(snaps[k_snap]).ez_rows(snap_rows, cols)      # [y, x]
        info["snapshot_for_figure"] = dict(file=snaps[k_snap].name, time_ns=float(times[k_snap]))
        results.append(dict(info=info, x=xrel, amp=amp, img=img, t_snap=float(times[k_snap])))
        note = "  NOTE: the wave through the regolith beside the target arrives within the gate" if reg_in_gate else ""
        fd = info.get("fitted_decay_length_cm", {})
        print(f"  depth {z:.3f} m ({frac:.0%}): t_d = {t_d:.2f} ns (regolith {t_reg:.2f} ns), "
              f"{len(sel)} snapshots" + (f", decay L/R = {fd.get('left')} / {fd.get('right')} cm" if fd else "") + note)
    if not results:
        return 1

    # 図
    from matplotlib.patches import Rectangle
    nc = len(results)
    xm = np.linspace(xrel.min(), xrel.max(), 600)
    zimg = y_surf - sy[snap_rows]                                   # 地表からの深さ
    dxs = s0.spacing[0]
    ext = [xrel.min() - dxs / 2, xrel.max() + dxs / 2, zimg.max() + dxs / 2, zimg.min() - dxs / 2]
    ratio = (ext[2] - ext[3]) / (ext[1] - ext[0])                   # スナップショットの縦横比（縦横の縮尺をほぼ同じにする）
    fig, axes = plt.subplots(2, nc, figsize=(5.0 * nc, 4.0 * ratio + 5.6), sharex="col", squeeze=False,
                             layout="constrained", gridspec_kw=dict(height_ratios=[ratio, 1.0]))
    im = None
    for k, r in enumerate(results):
        a0, a1 = axes[0, k], axes[1, k]
        vmax = float(np.abs(r["img"]).max()) or 1.0
        im = a0.imshow(r["img"][::-1] / vmax, extent=ext,          # 行は y の小さい順なので上下を反転
                       cmap="bwr", vmin=-1, vmax=1, origin="upper", interpolation="nearest")
        a0.add_patch(Rectangle((-w / 2, d_top), w, h, fill=False, edgecolor="k", lw=1.0))
        a0.axhline(r["info"]["depth_m"], color="k", ls="--", lw=1.4)
        a0.set_aspect("auto")
        a0.grid(False)
        a0.set_title(f"Depth {r['info']['depth_m']:.2f} m ({r['info']['fraction']:.0%}), t = {r['t_snap']:g} ns")
        a1.axvspan(-w / 2, w / 2, color="0.3", alpha=0.15, lw=0,
                   label="Void" if eps_t < eps_b else ("Boulder" if tname == "rock" else tname.capitalize()))
        a1.plot(r["x"], r["amp"], color="k", lw=1.6, label="Simulation")
        if mode:
            a1.plot(xm, mode_shape(xm, w, kx, gamma), color="r", ls="--", lw=1.6, label="Fundamental mode")
        a1.set_ylim(0, 1.3)
        a1.set_xlabel("Distance from target center (m)")
    axes[0, 0].set_ylabel("Depth (m)")
    axes[1, 0].set_ylabel("Normalized envelope")
    axes[1, 0].legend(loc="upper right", frameon=False)
    fig.colorbar(im, ax=axes[0, :].tolist(), label="Normalized Ez", shrink=0.8)
    for ext_ in FORMATS:
        fig.savefig((out / "profile").with_suffix("." + ext_), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 1 つの深さ（SINGLE_FRACTION）だけの図
    label_target = "Void" if eps_t < eps_b else ("Boulder" if tname == "rock" else tname.capitalize())
    single = [r for r in results if math.isclose(r["info"]["fraction"], SINGLE_FRACTION)]
    if single:
        plot_single(single[0], w, h, d_top, ext, xm, mode, label_target, out / f"profile_{SINGLE_FRACTION * 100:.0f}")
    else:
        print(f"note: no result at {SINGLE_FRACTION:.0%} of the height; the single-depth figure is skipped")

    with open(out / "profiles.csv", "w", newline="", encoding="utf-8") as fh:
        wtr = csv.writer(fh)
        wtr.writerow(["depth_m", "distance_from_target_centre_m", "distance_from_antenna_m",
                      "normalized_envelope", "model"])
        for r in results:
            mod = mode_shape(r["x"], w, kx, gamma) if mode else np.full(r["x"].size, np.nan)
            for xv, av, mv in zip(r["x"], r["amp"], mod):
                wtr.writerow([f"{r['info']['depth_m']:.4f}", f"{xv:.4f}", f"{xv + xc - x_ant:.4f}",
                              f"{av:.5g}", "" if not np.isfinite(mv) else f"{mv:.5g}"])

    summary = dict(script=dict(name=Path(__file__).name, version=VERSION),
                   created=datetime.now().astimezone().isoformat(timespec="seconds"),
                   geometry=str(gpath), snapshot_dir=str(snap_dir), snapshot_dt_ns=dt_ns, case_id=case_id,
                   target=dict(material=tname, width_m=w, height_m=h, top_depth_m=d_top,
                               centre_from_antenna_m=xc - x_ant, eps_target=eps_t, eps_background=eps_b),
                   antenna=dict(x_m=x_ant, height_m=h_ant), surface_y_m=y_surf,
                   frequency_hz=FREQ_HZ, delta_t_ns=DELTA_T_NS, gate_half_ns=GATE_NS, upsample=UPSAMPLE,
                   model=(dict(kx_per_m=kx, decay_length_cm=100 / gamma) if mode else None),
                   depths=[r["info"] for r in results])
    (out / "profile_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
