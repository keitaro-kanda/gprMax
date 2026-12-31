#!/usr/bin/env python3
"""
echo_overlap_test.py  --  エコーの重なりによる極性の変化の検証（4 章）
=====================================================================

底面のエコー R_B に、上面の角から出て底面で反射した成分 R_CL'、R_CR' が重なったときの合成波形を、
原稿 2.5 節と同じ方法（polarity_core.ncc_face と同じ式）で判定する。

    y(t) = s(t) + a * s(t - dt)

  t     合成計算だけの時間軸（シミュレーションの時間軸とは別）。R_B の主ピークを t = 0 とする
  s(t)  送信波形（analyze_polarity.py が切り出したもの。traces.npz の template）。主ピークが t = 0、
        主ピークの振幅が 1。第 1 項 s(t) が R_B を表す
  a     R_B に対する R_CL' + R_CR' の振幅比。a > 0 は R_B と同じ極性、a < 0 は逆の極性
  dt    R_CL'、R_CR' の R_B に対する遅れ（>= 0）

送受信点の間隔 0 m で反射体は左右対称なので、R_CL' と R_CR' は同時に届く。2 つをまとめて
振幅比 a の 1 つの波として扱う。R_B の期待される極性は送信波形と同じ（Type 1 = N-P-N）とする。
期待される極性が逆の場合（空洞の底面など）は全体の符号を反転するだけで、結論は同じ。

判定は実際の解析と同じ設定（時間窓 [-T_w, T_w]、|t'| <= LAG_MAX、|rho| < RHO_MIN は Type 3）。
T_w、LAG_MAX、RHO_MIN は analysis_settings.json の値を使う。
あわせて、t' を動かす範囲だけを LAG_MAX_EXTRA_NS の各値に変えた結果も、別のフォルダに自動で作る
（時間窓 T_w と閾値は変えない）。Type の境界が t' の範囲で決まっているかを確かめるため。
（コードの内部では、時間軸の途中の標本 tau を t = 0 として計算している。結果は同じ）

    python echo_overlap_test.py

実行すると、解析フォルダ（traces.npz と analysis_settings.json があるフォルダ）を尋ねる
（既定は analyze_polarity.py の CAMPAIGN_DIR / analysis / ANALYSIS_NAME。Enter だけで既定値）。
Δt と a の範囲・刻み、波形の例の Δt と a、照合する組の数、出力形式、出力フォルダは、冒頭の定数で決める。

出力（既定は <解析フォルダ>/overlap_test/）
  overlap_map.png/.pdf        横軸 dt、縦軸 a、色 一致度（rho x 期待される極性の符号）。
                              等高線は MAP_LEVELS（正と 0 は実線、負は点線。太さは全て同じ）で、
                              値を線の上に書く。一致度が隣の格子点との間で跳ぶ所（JUMP_MIN）には線を引かない
                              a = 0 に白の点線（上が R_B と同じ極性、下が逆の極性）
  overlap_map_marked.png/.pdf 同じマップに、波形の例の位置（MAP_MARKS の a と dt）を、記号入りの白い丸で示したもの。
                              既定の結果だけに作る（t' の範囲を変えた結果には作らない）
  overlap_examples.png/.pdf   合成波形の例。行が a、列が dt。A-scan 図の拡大パネルと同じ描き方で、
                              黒の実線が y(t)、blue の破線が第 1 項 s(t)（R_B）、green の点線が第 2 項（R_C）、
                              赤の実線が最も合った位置 t' に置いた s(t - t')、
                              灰色の帯が時間窓 [-T_w, T_w]、下端の黒いバーが t' を動かした範囲。
                              右下に一致度（Agreement score）と Type を書く
  overlap_results.csv         dt、a ごとの rho、最も合った t'（lag_best_ns）、t' = 0 での rho（rho_at_tau）、極性、Type
  overlap_threshold.csv       dt ごとに、Type 2 になる最小の |a|（同じ極性 / 逆の極性）
  overlap_settings.json       設定と要約
  custom/overlap_custom_a{a}.png/.pdf  指定した a と dt の合成波形（a ごとに 1 枚。1 行に dt の数だけパネルを並べる）。
                              ファイル名の a は小数点を p にする（例 a = -1.5 は overlap_custom_a-1p50）。
                              描き方と中身は overlap_examples と同じ。指定はスクリプトと同じフォルダの
                              overlap_custom.json（無ければ作らない）
  custom/overlap_custom.csv   指定した a、dt ごとの rho、最も合った t'、t' = 0 での rho、一致度、極性、Type

t' の範囲を変えた結果は、LAG_MAX_EXTRA_NS の値ごとに、出力フォルダと同じ階層の
<出力フォルダ名>_lag{値 ns}/（例 overlap_test_lag0.20/、overlap_test_lag0.80/）に同じファイルを書く。

overlap_custom.json の書き方（a ごとのグループ。dt の数は自由）
  {"groups": [{"a": -1.5, "delta_t_ns": [0.2, 0.45, 0.52]},
              {"a": 1.8, "delta_t_ns": [1.2, 1.3]}]}

図にはグリッド線と補助目盛りを描く。
"""
from __future__ import annotations

import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import polarity_core as pc   # noqa: E402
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

VERSION = "1.6.0"
# 波形の例の図は analyze_polarity.py の A-scan 図（拡大パネル）と同じ描き方
COLOR_SUM = "k"            # 合成波形 y(t)（black）
COLOR_FIT = "r"            # 最も合った位置に置いた送信波形 s(t - t')（red）
COLOR_WINDOW = "0.9"       # 時間窓（light gray）
COLOR_LAG = "k"            # t' を動かした範囲（下端の黒いバー）
COLOR_RB = "tab:blue"      # 第 1 項 s(t) = R_B（blue、破線）
COLOR_RC = "tab:green"     # 第 2 項 a s(t - dt) = R_C（green、点線）
LS_RB, LS_RC = "dashed", "dotted"
LW_PART = 1.1              # 成分の線（y(t) と s(t - t') より細く）
YMIN_FACTOR = 1.5          # 縦軸の下端 = -YMIN_FACTOR x 上端（右下の文字が波形に重ならないように下を広げる）
T0_LINE_YMIN = 0.32        # t = 0 の破線の下端（軸の高さに対する割合。右下の文字にかからないようにする）
# 極性マップの等高線の値（±RHO_MIN が Type の境界）と線の太さ
MAP_LEVELS = [-0.9, -0.5, 0.0, 0.5, 0.9]
MAP_LW = 1.2
# 隣の格子点との score の差がこれを超えたら「跳び」とみなし、そこには等高線を引かない。
# ncc_v02 の刻み（dt 0.01 ns、a 0.01）では、滑らかな所の差は 99.9% が 0.03 以下、跳びは 0.2 を超える
JUMP_MIN = 0.2
# 等高線の値を書く位置（dt [ns], a）。書かない値は空のリスト、無い値は matplotlib が自動で置く。
# 範囲や閾値を変えたときは位置を見直す
MAP_LABEL_POS = {0.9: [(1.45, 0.55), (1.0, -0.88)], 0.5: [(1.15, 1.25), [1.75, -2.70]], -0.5: [(1.15, 2.20)],
                 -0.9: [(0.2, -1.1)]}
# 印ありのマップ（overlap_map_marked）に示す波形の例: (記号, a, dt [ns])。記号は原稿の図のパネル番号
MAP_MARKS = [("b", -1.5, 0.2), ("c", -1.5, 0.4), ("d", -1.5, 0.6),
             ("e", 2.0, 0.6), ("f", 2.0, 1.2), ("g", 2.0, 1.8)]
MARK_SIZE = 19                     # 印（白い丸）の直径 [pt]
MAP_LABEL_POS_MARKED = {**MAP_LABEL_POS, -0.5: [(1.25, 2.75)]}   # f の印と重ならないように -0.5 の値だけ動かす
# 既定の結果に加えて自動で作る、t' を動かす範囲 [ns]（時間窓 T_w と閾値は変えない）。
# 送信波形の自己相関が最初に 0 になる時間（ncc_v02 で 0.47 ns）より広い値では、ずれた位置の山で
# 逆符号に合う判定が起きうる。空のリストにすると既定の結果だけを作る
LAG_MAX_EXTRA_NS = [0.2, 0.8]
# 計算の範囲と出力（めったに変えないもの）
OUT_DIR = None                     # 出力フォルダ。None なら <解析フォルダ>/overlap_test
DT_MAX_NS, DT_STEP_NS = 3.0, 0.01  # 遅れ dt の最大と刻み [ns]
A_MAX, A_STEP = 3.0, 0.01          # 振幅比 |a| の最大と、a の刻み
EXAMPLE_DT_NS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5]   # 波形の例の dt [ns]（列）
EXAMPLE_A = [2.0, 1.0, -1.0, -2.0]                  # 波形の例の a（行）
CHECK_N = 200                      # polarity_core.ncc_face と照合する (dt, a) の組の数（0 で照合しない）
FORMATS = ["png", "pdf"]           # 出力形式
CUSTOM_JSON = HERE / "overlap_custom.json"   # 指定した a と dt の合成波形の指定（スクリプトと同じフォルダ）
CUSTOM_SUBDIR = "custom"           # その図と csv をまとめるサブフォルダ（出力フォルダの中）
CUSTOM_FIG_H = 3.4                 # その図の高さ [in]（横幅はパネルの数に比例。1 枚あたり overlap_examples と同じ）


def get_options() -> SimpleNamespace:
    """解析フォルダだけを尋ね、ほかは冒頭の定数を使う"""
    return SimpleNamespace(analysis_dir=ask_path("解析フォルダ", CAMPAIGN_DIR / "analysis" / ANALYSIS_NAME),
                           dt_max=DT_MAX_NS, dt_step=DT_STEP_NS, a_max=A_MAX, a_step=A_STEP,
                           example_dt=EXAMPLE_DT_NS, example_a=EXAMPLE_A, check=CHECK_N, formats=FORMATS)


def hyphen(label: str) -> str:
    """NPN -> N-P-N"""
    return "-".join(label) if label else ""


# =============================================================================
# 入力
# =============================================================================
def load_inputs(analysis_dir: Path):
    p_npz = analysis_dir / "traces.npz"
    p_set = analysis_dir / "analysis_settings.json"
    for p in (p_npz, p_set):
        if not p.exists():
            sys.exit(f"not found: {p}")
    settings = json.loads(p_set.read_text(encoding="utf-8"))
    d = np.load(p_npz)
    s = np.asarray(d["template"], dtype=float)
    t_rel = np.asarray(d["template_t_rel"], dtype=float)
    dt = float(d["dt"])
    k = int(np.argmin(np.abs(t_rel)))
    tw = settings["transmitted_waveform"]
    tpl = pc.Template(s=s, peak_index=k, dt=dt, peak_time_s=float(tw.get("peak_time_s", math.nan)),
                      peak_amplitude=float(tw.get("peak_amplitude_v_per_m", math.nan)),
                      distance_m=float(tw.get("distance_m", math.nan)),
                      delta_t_s=float(d["delta_t"]), level=float(settings["method"]["template_level"]),
                      polarity=str(tw["polarity"]), side_peaks=tw.get("side_peaks", {}))
    m = settings["method"]
    return tpl, float(m["t_w_s"]), float(m["lag_max_s"]), float(m["rho_min"]), settings


# =============================================================================
# 合成波形と判定
# =============================================================================
class Synth:
    """tau を標本の上に置いた時間軸で、R_B と R_C の成分を作る"""

    def __init__(self, tpl: pc.Template, t_w_s: float, lag_max_s: float, dt_max_s: float):
        self.tpl = tpl
        self.dt = tpl.dt
        t_rel = tpl.t_rel
        pre = -t_rel[0]
        post = t_rel[-1]
        margin = int(math.ceil((pre + t_w_s + lag_max_s) / self.dt)) + 20
        self.i_tau = margin
        n = self.i_tau + int(math.ceil((dt_max_s + post + t_w_s + lag_max_s) / self.dt)) + 20
        self.t = np.arange(n) * self.dt
        self.tau = self.i_tau * self.dt
        self.t_w_s = t_w_s
        self.lag_max_s = lag_max_s

    def wave(self, delay_s: float) -> np.ndarray:
        """s(t - tau - delay)。標本の間は線形補間、送信波形の範囲の外は 0"""
        return np.interp(self.t - self.tau - delay_s, self.tpl.t_rel, self.tpl.s, left=0.0, right=0.0)

    def window_and_lags(self):
        """ncc_face と同じ窓と t' の標本"""
        dt, tau = self.dt, self.tau
        ia = int(math.ceil((tau - self.t_w_s) / dt - 1e-9))
        ib = int(math.floor((tau + self.t_w_s) / dt + 1e-9))
        c_lo = int(math.ceil((tau - self.lag_max_s) / dt - 1e-9))
        c_hi = int(math.floor((tau + self.lag_max_s) / dt + 1e-9))
        if c_lo > c_hi:
            c_lo = c_hi = self.i_tau
        return ia, ib, np.arange(c_lo, c_hi + 1)

    def shifted_templates(self) -> np.ndarray:
        """S[q, i] = s(t_i - t'_q)（窓の中の標本 i、t' の候補 q）。ncc_face の式と同じ添字"""
        ia, ib, cs = self.window_and_lags()
        L = self.tpl.s.size
        i = np.arange(ia, ib + 1)
        S = np.zeros((cs.size, i.size))
        for q, c in enumerate(cs):
            j = i - c + self.tpl.peak_index
            ok = (j >= 0) & (j < L)
            S[q, ok] = self.tpl.s[j[ok]]
        return S


def ncc_grid(syn: Synth, delays_s: np.ndarray, amps: np.ndarray):
    """
    全ての (dt, a) について、ncc_face と同じ rho を計算する。
    y = c1 + a c2 は a について線形なので、相関とエネルギーを成分ごとに計算して組み合わせる。
      分子  sum y s(t - t') = n1(t') + a n2(t')
      窓のエネルギー  E_y = E11 + 2 a E12 + a^2 E22
    返り値: rho_best, lag_best_s, rho_at_tau（いずれも [dt, a] の配列）
    """
    ia, ib, cs = syn.window_and_lags()
    S = syn.shifted_templates()                    # [q, i]
    es = syn.tpl.energy
    c1 = syn.wave(0.0)[ia:ib + 1]
    C2 = np.stack([syn.wave(d)[ia:ib + 1] for d in delays_s])     # [k, i]
    n1 = S @ c1                                    # [q]
    n2 = C2 @ S.T                                  # [k, q]
    e11 = float(c1 @ c1)
    e12 = C2 @ c1                                  # [k]
    e22 = np.sum(C2 ** 2, axis=1)                  # [k]
    A = amps[None, :]
    ey = e11 + 2.0 * A * e12[:, None] + A ** 2 * e22[:, None]     # [k, j]
    num = n1[None, None, :] + A[:, :, None] * n2[:, None, :]      # [k, j, q]
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = num / np.sqrt(ey * es)[:, :, None]
    rho = np.where((ey > 0)[:, :, None], rho, np.nan)
    qb = np.argmax(np.abs(np.nan_to_num(rho, nan=0.0)), axis=2)   # ncc_face と同じく最初の最大
    rho_best = np.take_along_axis(rho, qb[:, :, None], axis=2)[:, :, 0]
    lag_best = cs[qb] * syn.dt - syn.tau
    q0 = int(np.flatnonzero(cs == syn.i_tau)[0]) if np.any(cs == syn.i_tau) else int(np.argmin(np.abs(cs - syn.i_tau)))
    rho_at_tau = rho[:, :, q0]
    return rho_best, lag_best, rho_at_tau


def classify_grid(rho_best: np.ndarray, rho_min: float, transmitted: str, expected: str):
    """polarity_core.classify と同じ規則（重なり・範囲外は無い）"""
    obs = np.where(rho_best > 0, transmitted, pc.flip_polarity(transmitted))
    obs = np.where(np.isfinite(rho_best) & (rho_best != 0), obs, "")
    typ = np.where(obs == expected, 1, 2)
    typ = np.where(~np.isfinite(rho_best) | (np.abs(rho_best) < rho_min), 3, typ)
    return obs, typ


def check_against_core(syn: Synth, delays_s, amps, rho_best, lag_best, typ, rho_min, transmitted, expected, n, rng):
    """無作為に選んだ (dt, a) で、合成波形を作って polarity_core.ncc_face / classify を直接呼び、照合する"""
    if n <= 0:
        return None
    ks = rng.integers(0, delays_s.size, n)
    js = rng.integers(0, amps.size, n)
    max_drho = 0.0
    n_bad = 0
    for k, j in zip(ks, js):
        y = syn.wave(0.0) + amps[j] * syn.wave(delays_s[k])
        r = pc.ncc_face(y, syn.dt, syn.tpl, syn.tau, syn.t_w_s, syn.lag_max_s)
        obs = pc.observed_polarity(r.rho_best, transmitted)
        t_core, _ = pc.classify(rho_best=r.rho_best, observed=obs, expected=expected, overlap=False,
                                out_of_range=r.out_of_range, rho_min=rho_min)
        if np.isfinite(r.rho_best):
            max_drho = max(max_drho, abs(r.rho_best - rho_best[k, j]))
        same_lag = math.isclose(r.lag_best_s, lag_best[k, j], abs_tol=1e-15) if np.isfinite(r.lag_best_s) else True
        if t_core != typ[k, j] or not same_lag:
            n_bad += 1
    return dict(n=int(n), max_abs_diff_rho=float(max_drho), n_mismatch_type_or_lag=int(n_bad))


# =============================================================================
# 図
# =============================================================================
def save(fig, base: Path, formats) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        fig.savefig(base.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def edges(v: np.ndarray) -> np.ndarray:
    d = np.diff(v)
    return np.concatenate([[v[0] - d[0] / 2], v[:-1] + d / 2, [v[-1] + d[-1] / 2]])


def plot_map(delays_ns, amps, score, rho_min, out: Path, formats, label_pos=None, marks=None):
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("0.6")
    pm = ax.pcolormesh(edges(delays_ns), edges(amps), np.ma.masked_invalid(score.T), cmap=cmap,
                       vmin=-1, vmax=1, shading="flat", rasterized=True)
    # 等高線: MAP_LEVELS。正と 0 は実線、負は点線。太さは全て MAP_LW。
    # score が隣の格子点との間で跳ぶ所（|差| > JUMP_MIN）は、その値が実際には現れないので線を引かない:
    # 跳びの両側の格子点を等高線の計算から外す（色はそのまま）。値は線の上に書く（線を中断する）
    z = jump_masked(score)
    for lev in MAP_LEVELS:
        if not (np.nanmin(z) < lev < np.nanmax(z)):
            continue
        ls = "dotted" if lev < 0 else "solid"
        cs = ax.contour(delays_ns, amps, z.T, levels=[lev], colors="k", linewidths=MAP_LW, linestyles=ls)
        text = f"{lev:g}".replace("-", "−")          # 目盛りと同じマイナス記号
        pos = (MAP_LABEL_POS if label_pos is None else label_pos).get(lev)
        if pos is None:                                    # 位置の指定がなければ matplotlib が置く
            ax.clabel(cs, inline=True, inline_spacing=8, fmt={lev: text})
        elif pos:                                          # 空のリストなら値を書かない
            ax.clabel(cs, inline=True, inline_spacing=8, fmt={lev: text}, manual=pos)
    # a = 0（上が R_B と同じ極性、下が逆の極性）に白の点線
    ax.axhline(0.0, color="w", lw=MAP_LW, ls="dotted")
    for name, a, dly in (marks or []):                     # 波形の例の位置（記号入りの白い丸）
        ax.plot(dly, a, marker="o", ms=MARK_SIZE, color="w", mec="k", mew=1.0, ls="none", zorder=4)
        ax.text(dly, a, name, ha="center", va="center_baseline", zorder=5)
    ax.set_xlabel(r"Delay of $R_{\rm C}'$, $\Delta t$ (ns)")
    ax.set_ylabel(r"Amplitude ratio $a$")
    cb = fig.colorbar(pm, ax=ax, ticks=[-1, -rho_min, 0, rho_min, 1])
    cb.set_label("Agreement score")
    for lev in MAP_LEVELS:
        cb.ax.axhline(lev, color="k", ls="dotted" if lev < 0 else "solid", lw=MAP_LW)
    save(fig, out, formats)


def jump_masked(score: np.ndarray) -> np.ndarray:
    """隣の格子点との差が JUMP_MIN を超える所（跳び）の両側の点を NaN にした score を返す（等高線用）"""
    z = score.astype(float).copy()
    bad = ~np.isfinite(z)
    d0 = np.abs(np.diff(score, axis=0)) > JUMP_MIN
    d1 = np.abs(np.diff(score, axis=1)) > JUMP_MIN
    bad[:-1, :] |= d0
    bad[1:, :] |= d0
    bad[:, :-1] |= d1
    bad[:, 1:] |= d1
    z[bad] = np.nan
    return z


def draw_example(ax, syn: Synth, a, dly, rho_min, transmitted, expected, xlim):
    """合成波形 1 つのパネル（overlap_examples と overlap_custom で共通）。判定の結果を返す"""
    t_ns = (syn.t - syn.tau) * 1e9          # 合成計算の時間軸 t（R_B の主ピーク = 0）
    tw = syn.t_w_s * 1e9
    lag = syn.lag_max_s * 1e9
    c1 = syn.wave(0.0)
    c2 = a * syn.wave(dly * 1e-9)
    y = c1 + c2
    r = pc.ncc_face(y, syn.dt, syn.tpl, syn.tau, syn.t_w_s, syn.lag_max_s)
    obs = pc.observed_polarity(r.rho_best, transmitted)
    typ, _ = pc.classify(rho_best=r.rho_best, observed=obs, expected=expected, overlap=False,
                         out_of_range=r.out_of_range, rho_min=rho_min)
    ax.axvspan(-tw, tw, color=COLOR_WINDOW, lw=0, zorder=0)
    ax.axvspan(-lag, lag, ymin=0, ymax=0.04, color=COLOR_LAG, lw=0, zorder=1)
    ax.axvline(0.0, ymin=T0_LINE_YMIN, color="0.3", ls="--", lw=1.0, zorder=1)
    ax.plot(t_ns, c1, color=COLOR_RB, ls=LS_RB, lw=LW_PART, zorder=2)
    ax.plot(t_ns, c2, color=COLOR_RC, ls=LS_RC, lw=LW_PART, zorder=2)
    ax.plot(t_ns, y, color=COLOR_SUM, lw=1.3, zorder=3)
    if np.isfinite(r.rho_best):        # 最も合った t' に、最小二乗の倍率で置いた s(t - t')
        ax.plot((syn.tpl.t_rel + r.lag_best_s) * 1e9, r.amplitude_ls * syn.tpl.s,
                color=COLOR_FIT, lw=1.3, alpha=0.9, zorder=4)
    score = r.rho_best * (1.0 if expected == transmitted else -1.0)      # 一致度 = rho x 期待される極性の符号
    ax.text(0.97, 0.05, f"Agreement score = {score:+.2f}\nType {typ}", transform=ax.transAxes,
            ha="right", va="bottom")
    ax.set_xlim(*xlim)
    return r, obs, typ


def example_legend(fig, ncol=6):
    handles = [Line2D([], [], color=COLOR_SUM, lw=1.3, label=r"s$_{\mathrm{syn}}$(t)"),   # 原稿の s_syn(t)。コードの中では y
               Line2D([], [], color=COLOR_RB, ls=LS_RB, lw=LW_PART, label="s(t)"),
               Line2D([], [], color=COLOR_RC, ls=LS_RC, lw=LW_PART, label=r"$R_{\rm C}'$"),
               Line2D([], [], color=COLOR_FIT, lw=1.3, alpha=0.9, label="s(t - t')"),
               Patch(color=COLOR_WINDOW, label="Time window"),
               Patch(color=COLOR_LAG, label="Range of $t'$")]
    fig.legend(handles=handles, loc="lower center", ncol=ncol, frameon=False, bbox_to_anchor=(0.5, 1.0))


def example_xlim(syn: Synth, dts_ns):
    return (-syn.t_w_s * 1e9 - 0.4, max(dts_ns) + syn.tpl.t_rel[-1] * 1e9 + 0.3)


def plot_examples(syn: Synth, ex_dt_ns, ex_a, rho_min, transmitted, expected, out: Path, formats):
    nr, nc = len(ex_a), len(ex_dt_ns)
    fig, axes = plt.subplots(nr, nc, figsize=(3.2 * nc + 1.2, 2.4 * nr + 1.0), sharex=True, sharey=True,
                             squeeze=False)
    xlim = example_xlim(syn, ex_dt_ns)
    for i, a in enumerate(ex_a):
        for j, dly in enumerate(ex_dt_ns):
            ax = axes[i, j]
            draw_example(ax, syn, a, dly, rho_min, transmitted, expected, xlim)
            if i == 0:
                ax.set_title(f"$\\Delta t$ = {dly:g} ns")
            if j == 0:
                ax.set_ylabel(f"$a$ = {a:+g}")
    ymax = max(1.0 + max(abs(a) for a in ex_a), 1.2)
    axes[0, 0].set_ylim(-YMIN_FACTOR * ymax, ymax)
    fig.supxlabel(r"$t$ (ns)", fontsize=figure_style.FS_LABEL)
    fig.supylabel("Normalized amplitude", fontsize=figure_style.FS_LABEL)
    example_legend(fig)
    fig.tight_layout()
    save(fig, out, formats)


def load_custom():
    """overlap_custom.json の [(a, [dt, ...]), ...]。無ければ None"""
    if not CUSTOM_JSON.exists():
        print(f"note: {CUSTOM_JSON.name} not found next to this script; overlap_custom is skipped")
        return None
    d = json.loads(CUSTOM_JSON.read_text(encoding="utf-8"))
    groups = [(float(g["a"]), [float(v) for v in g["delta_t_ns"]]) for g in d.get("groups", [])
              if len(g.get("delta_t_ns", [])) > 0]
    return groups or None


def plot_custom(syn: Synth, groups, rho_min, transmitted, expected, out_dir: Path, formats):
    """a ごとに 1 枚（1 行、dt の数だけパネル）。描き方は overlap_examples と同じ。結果の行を返す"""
    out_dir = out_dir / CUSTOM_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    sign_exp = 1.0 if expected == transmitted else -1.0
    rows = []
    for a, dts in groups:
        nc = len(dts)
        fig, axes = plt.subplots(1, nc, figsize=(3.2 * nc + 1.2, CUSTOM_FIG_H), sharex=True, sharey=True,
                                 squeeze=False)
        xlim = example_xlim(syn, dts)
        for j, dly in enumerate(dts):
            ax = axes[0, j]
            r, obs, typ = draw_example(ax, syn, a, dly, rho_min, transmitted, expected, xlim)
            ax.set_title(f"$\\Delta t$ = {dly:g} ns")
            if j == 0:
                ax.set_ylabel(f"$a$ = {a:+g}")
            rows.append([f"{a:.4f}", f"{dly:.4f}", f"{r.rho_best:.5f}", f"{r.lag_best_s*1e9:.4f}",
                         f"{r.rho_at_tau:.5f}", f"{r.rho_best*sign_exp:.5f}", hyphen(obs), int(typ)])
        ymax = max(1.0 + abs(a), 1.2)
        axes[0, 0].set_ylim(-YMIN_FACTOR * ymax, ymax)
        fig.supxlabel(r"$t$ (ns)", fontsize=figure_style.FS_LABEL)
        fig.supylabel("Normalized amplitude", fontsize=figure_style.FS_LABEL)
        example_legend(fig, ncol=6 if nc >= 3 else 3)
        fig.tight_layout()
        save(fig, out_dir / ("overlap_custom_a" + f"{a:+.2f}".replace(".", "p")), formats)   # 例 a-1p50
    with open(out_dir / "overlap_custom.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["a", "delta_t_ns", "rho_best", "lag_best_ns", "rho_at_tau", "agreement_score",
                    "observed_polarity", "type"])
        w.writerows(rows)
    return rows


# =============================================================================
# main
# =============================================================================
def main():
    args = get_options()
    adir = args.analysis_dir
    tpl, t_w_s, lag_max_s, rho_min, settings = load_inputs(adir)
    out = Path(OUT_DIR) if OUT_DIR else adir / "overlap_test"
    # 既定: analysis_settings.json の設定（t' の範囲も含む）
    run_one(args, adir, out, tpl, t_w_s, lag_max_s, rho_min, settings, lag_override=False)
    # t' の範囲だけを変えた結果を、同じ階層の別フォルダに追加する
    lag0 = tpl.first_zero_of_autocorrelation_s()
    for lag_ns in LAG_MAX_EXTRA_NS:
        if math.isclose(lag_ns * 1e-9, lag_max_s, rel_tol=1e-6):
            continue                      # 既定と同じ値は作らない
        if lag_ns * 1e-9 > lag0:
            print(f"note: lag max {lag_ns:g} ns is wider than the first zero of the template autocorrelation "
                  f"({lag0*1e9:.2f} ns); a side lobe can be matched with the opposite sign")
        run_one(args, adir, out.parent / f"{out.name}_lag{lag_ns:.2f}", tpl, t_w_s, lag_ns * 1e-9, rho_min,
                settings, lag_override=True)


def run_one(args, adir: Path, out: Path, tpl, t_w_s, lag_max_s, rho_min, settings, lag_override: bool):
    out.mkdir(parents=True, exist_ok=True)
    transmitted = tpl.polarity            # 例 NPN
    expected = transmitted                # R_B の期待される極性 = 送信波形と同じ

    n_dt = int(round(args.dt_max / args.dt_step)) + 1
    delays_ns = np.round(np.arange(n_dt) * args.dt_step, 10)
    n_a = int(round(args.a_max / args.a_step))
    amps = np.round(np.arange(-n_a, n_a + 1) * args.a_step, 10)
    delays_s = delays_ns * 1e-9

    custom = load_custom()
    dt_max_custom = max((max(d) for _, d in custom), default=0.0) * 1e-9 if custom else 0.0
    syn = Synth(tpl, t_w_s, lag_max_s, max(delays_s.max(), dt_max_custom))
    print(f"template: {hyphen(transmitted)}, {tpl.s.size} samples, dt = {tpl.dt*1e12:.2f} ps; "
          f"T_w = {t_w_s*1e9:g} ns, lag max = {lag_max_s*1e9:g} ns, rho_min = {rho_min:g}")
    print(f"grid: dt 0-{delays_ns[-1]:g} ns ({delays_ns.size}), a {amps[0]:g}-{amps[-1]:g} ({amps.size})")

    rho_best, lag_best, rho_at_tau = ncc_grid(syn, delays_s, amps)
    obs, typ = classify_grid(rho_best, rho_min, transmitted, expected)
    sign_exp = 1.0 if expected == transmitted else -1.0
    score = rho_best * sign_exp

    chk = check_against_core(syn, delays_s, amps, rho_best, lag_best, typ, rho_min, transmitted, expected,
                             args.check, np.random.default_rng(0))
    if chk:
        print(f"check vs polarity_core.ncc_face ({chk['n']} pairs): max |d rho| = {chk['max_abs_diff_rho']:.2e}, "
              f"type/lag mismatches = {chk['n_mismatch_type_or_lag']}")

    # ---- csv
    with open(out / "overlap_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["delta_t_ns", "a", "rho_best", "lag_best_ns", "rho_at_tau", "agreement_score",
                    "observed_polarity", "type"])
        for k, d in enumerate(delays_ns):
            for j, a in enumerate(amps):
                w.writerow([f"{d:.4f}", f"{a:.4f}", f"{rho_best[k, j]:.5f}", f"{lag_best[k, j]*1e9:.4f}",
                            f"{rho_at_tau[k, j]:.5f}", f"{score[k, j]:.5f}", hyphen(obs[k, j]), int(typ[k, j])])

    # ---- dt ごとに Type 2 になる最小の |a|
    pos = amps > 0
    neg = amps < 0
    thr_rows = []
    for k, d in enumerate(delays_ns):
        row = [f"{d:.4f}"]
        for m in (pos, neg):
            aa = np.abs(amps[m])
            hit = aa[typ[k, m] == 2]
            row.append(f"{hit.min():.2f}" if hit.size else "")
        thr_rows.append(row)
    with open(out / "overlap_threshold.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["delta_t_ns", "min_abs_a_type2_same", "min_abs_a_type2_opposite"])
        w.writerows(thr_rows)

    # ---- 要約
    def summarize(mask):
        t = typ[:, mask]
        sub = score[:, mask]
        k2, j2 = np.nonzero(t == 2)
        a_sub = amps[mask]
        info = dict(n=int(t.size), n_type1=int(np.sum(t == 1)), n_type2=int(np.sum(t == 2)),
                    n_type3=int(np.sum(t == 3)), min_score=float(np.nanmin(sub)))
        if k2.size:
            info["type2_delta_t_ns_range"] = [float(delays_ns[k2].min()), float(delays_ns[k2].max())]
            info["type2_min_abs_a"] = float(np.abs(a_sub[j2]).min())
        return info

    summary = {"same_polarity_a_gt_0": summarize(pos), "opposite_polarity_a_lt_0": summarize(neg)}
    for key, v in summary.items():
        extra = ""
        if "type2_delta_t_ns_range" in v:
            extra = (f", Type 2 at dt = {v['type2_delta_t_ns_range'][0]:g}-{v['type2_delta_t_ns_range'][1]:g} ns, "
                     f"|a| >= {v['type2_min_abs_a']:g}")
        print(f"{key}: Type 1/2/3 = {v['n_type1']}/{v['n_type2']}/{v['n_type3']}, "
              f"min score = {v['min_score']:+.3f}{extra}")

    # ---- 図
    # 等高線の値の位置（MAP_LABEL_POS）は既定の設定に合わせてあるので、t' の範囲を変えたときは自動で置く
    plot_map(delays_ns, amps, score, rho_min, out / "overlap_map", args.formats,
             label_pos={} if lag_override else None)
    if not lag_override:                  # 波形の例の位置に印を付けたマップ（既定の結果だけ）
        plot_map(delays_ns, amps, score, rho_min, out / "overlap_map_marked", args.formats,
                 label_pos=MAP_LABEL_POS_MARKED, marks=MAP_MARKS)
    plot_examples(syn, args.example_dt, args.example_a, rho_min, transmitted, expected,
                  out / "overlap_examples", args.formats)
    if custom:
        rows = plot_custom(syn, custom, rho_min, transmitted, expected, out, args.formats)
        print(f"overlap_custom: {len(custom)} figure(s), {len(rows)} panel(s)")

    meta = dict(
        script=dict(name=Path(__file__).name, version=VERSION),
        analysis_dir=str(adir), created=datetime.now().astimezone().isoformat(timespec="seconds"),
        model="y(t) = s(t) + a s(t - dt); t = 0 at the main peak of R_B; R_CL' and R_CR' combined; "
              "expected polarity of R_B = transmitted",
        transmitted_polarity=hyphen(transmitted), t_w_s=t_w_s, lag_max_s=lag_max_s, rho_min=rho_min,
        lag_max_overridden=lag_override,
        lag_max_s_in_analysis_settings=float(settings["method"]["lag_max_s"]),
        grid=dict(dt_ns=[float(delays_ns[0]), float(delays_ns[-1]), args.dt_step],
                  a=[float(amps[0]), float(amps[-1]), args.a_step]),
        template_autocorrelation_first_zero_s=tpl.first_zero_of_autocorrelation_s(),
        check_against_polarity_core=chk, summary=summary,
        custom=([dict(a=a, delta_t_ns=d) for a, d in custom] if custom else None),
        source_settings=dict(analysis_name=settings.get("analysis_name"),
                             script=settings.get("script")),
    )
    (out / "overlap_settings.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"written: {out}")


if __name__ == "__main__":
    main()