"""
月の水氷の観測をまとめた図を作るスクリプト。2種類の図と、その各パネルを個別に出力する。
- 装置の図（instrument_*）：横軸＝文献。上段＝水平分解能 (m)、下段＝深さ (m)
- 結果の図（results_*）  ：上段＝濃度 (wt%)（横軸＝文献と場所）、下段＝存在形態×観測場所
点や線の色で観測手法を区別する。

対象は「査読済みの観測論文」の推定値のみ。不検出・推定不可も載せる。
各文献の直前のコメントに、書誌情報（第一著者・年・題名・雑誌・URL・DOI）と、値の記載箇所を書く。
ページ番号は、コメントに示した版（URL先）のもの。原文で確認できなかった値は入れていない。

データの書き方
- res_m : 水平分解能 (m)。論文に記載がなければキーなし
- depth : {"top": 上端 m, "bottom": 下端 m (None なら下に開く), "kind": "estimate" / "approx" / "not detected"}
          approx は、論文の定性的な表現（"a few meters" など）を図のために数値で仮置きしたもの
- wt    : 場所ごとの濃度のリスト。各要素は "loc"（図の場所ラベル）と以下のどれか
          {"type": "value", "v": 値, "err": (下側誤差, 上側誤差) または None}
          {"type": "range", "lo": 下限, "hi": 上限} / {"type": "lower" or "upper", "v": 値} / {"type": "n/a"}（推定不可）
- form  : [(場所のリスト, 形態, 判定), ...]  場所は SITES の名前（クレーター名または地域）
          判定は "evidence"（根拠あり）/ "consistent"（整合）/ "not detected"（不検出）/ "inconclusive"（判断不能）
"""

import os
import matplotlib.pyplot as plt
from matplotlib.legend import Legend
from matplotlib.lines import Line2D

FORMS = ["Surface frost", "Grains in regolith", "Under dry layer", "Thick ice-rich layer", "Thick clean ice"]
SITES = ["Cabeus", "Shackleton", "Shoemaker", "Haworth", "Faustini", "de Gerlache", "Sverdrup", "Slater",
         "Rozhdestvenskiy (N)", "S polar region", "N polar region"]  # クレーター名（南→北）、地域
METHOD_COLORS = {"LCROSS impact": "C0", "Neutron": "C1", "NIR spectra": "C2",
                 "Optical reflectance": "C3", "Radar": "C4", "Topography": "C5"}
SOUTH_CRATERS = ["Shoemaker", "Haworth", "Faustini", "Shackleton", "de Gerlache", "Sverdrup", "Slater"]
BOTH_POLES = ["S polar region", "N polar region"]

data = [
    # Feldman, W. C. (1998). Fluxes of Fast and Epithermal Neutrons from Lunar Prospector: Evidence for Water Ice
    #   at the Lunar Poles. Science, 281(5382), 1496–1500.
    #   URL: https://www.lpl.arizona.edu/~shane/PTYS_395_MOON/reading/feldman_etal_science_1998.pdf
    #   DOI: 10.1126/science.281.5382.1496
    #   場所: 両極（北は Peary 縁など、南は極付近の SPA 盆地縁など）… p.1499、Fig. 8
    #   分解能: 熱外中性子の足跡 37,100 km² … p.1499 → 等面積円の直径 約217 km に換算（換算は本スクリプト）
    #   深さ: 乾燥層「最大 40 cm」の下に氷 … p.1496 Abstract、p.1499 Discussion
    #         （p.1499 の「深さ 2 m まで」は質量見積もりの仮定なので、下端は描かない）
    #   濃度: 推定不可 … p.1499「モデルは一意でない（氷の濃度・面積・埋没深さ・多層構造の組み合わせ）」
    {"paper": "Feldman+ (1998)", "short": "Feldman98", "method": "Neutron", "res_m": 2.17e5,
     "depth": {"top": 0.4, "bottom": None, "kind": "estimate"},
     "wt": [{"loc": "Both poles", "type": "n/a"}],
     "form": [(BOTH_POLES, "Under dry layer", "evidence")]},

    # Campbell, B. A. (2003). Radar imaging of the lunar poles. Nature, 426(6963), 137–138.
    #   URL: https://link.springer.com/article/10.1038/426137a  DOI: 10.1038/426137a
    #   場所: 両極の永久影の床（クレーター名は原文で未確認のため地域単位）… p.137 Abstract
    #   分解能: 300 m 程度の地形まで … p.137 Abstract
    #   形態・深さ: 70 cm 波長レーダーは「数 m」透過するが、厚い氷の強いエコーは無い。
    #         氷があるなら分散粒子か薄い層 … p.137 Abstract
    #         （深さ 5 m は "several metres" の図示用の仮置き。数値は論文に無い）
    {"paper": "Campbell, B.+ (2003)", "short": "CampbellB03", "method": "Radar", "res_m": 300,
     "depth": {"top": 0.0, "bottom": 5.0, "kind": "not detected"},
     "form": [(BOTH_POLES, "Thick clean ice", "not detected"), (BOTH_POLES, "Grains in regolith", "consistent")]},

    # Campbell, D. B. (2006). No evidence for thick deposits of ice at the lunar south pole. Nature, 443(7113), 835–837.
    #   URL: https://www.nature.com/articles/nature05167  DOI: 10.1038/nature05167
    #   場所: Shackleton と南極域 … p.835 Abstract
    #   分解能: 20 m（波長 13 cm）… p.835 Abstract
    #   形態: 濃集した氷の証拠なし。LP の水素が氷なら、レゴリス中の分散粒子と整合 … p.835 Abstract
    {"paper": "Campbell, D.+ (2006)", "short": "CampbellD06", "method": "Radar", "res_m": 20,
     "form": [(["Shackleton", "S polar region"], "Thick clean ice", "not detected"),
              (["Shackleton", "S polar region"], "Grains in regolith", "consistent")]},

    # Colaprete, A. (2010). Detection of Water in the LCROSS Ejecta Plume. Science, 330(6003), 463–468.
    #   URL: https://www.chem.uci.edu/~unicorn/old/H2A/handouts/PDFs/LCROSSPaper.pdf  DOI: 10.1126/science.1186986
    #   場所: Cabeus 内の永久影（LCROSS 衝突地点）… p.463
    #   分解能: 分光計の視野 直径 約10 km（衝突後 8 s・20 s）… p.468 注35
    #   濃度: 5.6 ± 2.9 wt%（1σ）… p.463 Abstract、p.465 Table 1 "Average"、p.467 本文（注36）
    #   形態: 水の一部は氷粒子として放出 … p.464–465、Fig. 3B
    #   深さ: 推定値なし（p.467 注意点(ii)「試料深さは中性子の感度 ~0.7 m より深い可能性」のみ）
    {"paper": "Colaprete+ (2010)", "short": "Colaprete10", "method": "LCROSS impact", "res_m": 1.0e4,
     "wt": [{"loc": "Cabeus", "type": "value", "v": 5.6, "err": (2.9, 2.9)}],
     "form": [(["Cabeus"], "Grains in regolith", "evidence")]},

    # Miller, R. S. (2012). Enhanced hydrogen at the lunar poles: New insights from the detection of epithermal and
    #   fast neutron signatures. Journal of Geophysical Research: Planets, 117.
    #   URL: https://zendy.io/title/10.1029/2012je004112  DOI: 10.1029/2012JE004112
    #   場所: 両極。局在した水素は Shackleton … Abstract
    #   濃度: Shackleton に限局すると仮定した場合 ~0.7 wt% WEH … Abstract（手法は LP 中性子 + LRO/LEND）
    {"paper": "Miller+ (2012)", "short": "Miller12", "method": "Neutron",
     "wt": [{"loc": "Shackleton", "type": "value", "v": 0.7, "err": None}]},

    # Spudis, P. D. (2013). Evidence for water ice on the Moon: Results for anomalous polar craters from the LRO
    #   Mini-RF imaging radar. Journal of Geophysical Research: Planets, 118, 2016–2029.
    #   URL: https://ntrs.nasa.gov/api/citations/20150000268/downloads/20150000268.pdf  DOI: 10.1002/jgre.20156
    #   場所: 両極の「異常クレーター」群（個別名は未確認のため地域単位）… p.2016 Abstract
    #   形態・深さ: 内部だけ高 CPR のクレーターを、上部「数 m (upper couple of meters)」の比較的清浄な氷と解釈
    #         … p.2016 Abstract [1]（深さ 2 m は "couple of meters" の仮置き）
    {"paper": "Spudis+ (2013)", "short": "Spudis13", "method": "Radar",
     "depth": {"top": 0.0, "bottom": 2.0, "kind": "approx"},
     "form": [(BOTH_POLES, "Thick clean ice", "evidence")]},

    # Fa, W. (2013). Circular polarization ratio characteristics of impact craters from Mini-RF observations and
    #   implications for ice detection at the polar regions of the Moon. JGR: Planets, 118(8), 1582–1608.
    #   URL: https://openpolar.no/Record/ftpekinguniv:oai:localhost:20.500.11897%2F155604  DOI: 10.1002/jgre.20110
    #   場所: 極域と非極域の 70 以上のクレーター（個別名は未確認のため極域の地域単位）… Abstract
    #   形態: 異常クレーターの高 CPR は氷ではなく岩塊による可能性が高い … Abstract、Key Points
    {"paper": "Fa+ (2013)", "short": "Fa13", "method": "Radar",
     "form": [(BOTH_POLES, "Thick clean ice", "not detected")]},

    # Sanin, A. B. (2017). Hydrogen distribution in the lunar polar regions. Icarus, 283, 20–30.
    #   URL: https://experts.arizona.edu/en/publications/hydrogen-distribution-in-the-lunar-polar-regions/
    #   DOI: 10.1016/j.icarus.2016.06.002
    #   全文未確認。値は旧スクリプトのまま（記載箇所は不明）。
    #   Cabeus の 0.54 wt%（上部 ~1 m に一様と仮定）は NASA の解説資料で確認：
    #   https://science.nasa.gov/wp-content/uploads/2023/05/NuggetHydrogenAtTheLunarPoles20170210.pdf
    #   深さ 0–1 m は手法の仮定（Abstract "top ∼1 m layer"）
    {"paper": "Sanin+ (2017)", "short": "Sanin17", "method": "Neutron",
     "depth": {"top": 0.0, "bottom": 1.0, "kind": "approx"},
     "wt": [{"loc": "Cabeus", "type": "value", "v": 0.54, "err": (0.06, 0.07)},
            {"loc": "Shoemaker", "type": "value", "v": 0.51, "err": (0.04, 0.04)}]},

    # Fisher, E. A. (2017). Evidence for surface water ice in the lunar polar regions using reflectance measurements
    #   from the Lunar Orbiter Laser Altimeter and temperature measurements from the Diviner Lunar Radiometer
    #   Experiment. Icarus, 292, 74–85.
    #   URL: https://escholarship.org/content/qt5wq6z2wf/qt5wq6z2wf.pdf  DOI: 10.1016/j.icarus.2017.03.023
    #   場所: 信号は南極 5° 以内。明るい画素は Shoemaker、Haworth、Faustini、Shackleton、de Gerlache、Sverdrup、Slater。
    #         北は Aepinus・Hinshelwood・Hermite A の間の小さな集まり（限られた霜の可能性）… §3.2、§4.5、Fig. 11、§5
    #   分解能: 解析は 500 m × 500 m に再サンプル … §2（著者原稿 p.5）
    #   形態: 南極の最高温度 110 K 未満で反射率が急増 → 表面の霜。サブピクセルで不均質 … §4.1、§4.2、Fig. 10a
    #   濃度: wt% は推定していない（面積被覆率 7%、氷を含む画素 75% … §4.2、Fig. 10a、§5）
    {"paper": "Fisher+ (2017)", "short": "Fisher17", "method": "Optical reflectance", "res_m": 500,
     "wt": [{"loc": "South pole", "type": "n/a"}],
     "form": [(SOUTH_CRATERS + ["S polar region"], "Surface frost", "evidence"),
              (["N polar region"], "Surface frost", "consistent")]},

    # Li, S. (2018). Direct evidence of surface exposed water ice in the lunar polar regions. PNAS, 115(36), 8907–8912.
    #   URL: https://escholarship.org/content/qt2s7392x8/qt2s7392x8.pdf  DOI: 10.1073/pnas.1802345115
    #   場所: 両極の 20° 以内。南は Haworth、Shoemaker、Sverdrup、Shackleton 付近に集中。
    #         例として Faustini 縁、de Gerlache（南）、Rozhdestvenskiy（北）… p.8908、p.8911、Fig. 4
    #   分解能: M3 の画素 約280 m … p.8907 Abstract
    #   濃度: 一部の画素で、密な混合なら 30 wt% 以上（パッチ状なら 20 vol% 超）… p.8907 Abstract、p.8909、p.8911
    #   深さ: 光学表面（数 mm 未満）… p.8907 Abstract（3 mm は "a few millimeters" の仮置き）
    #   形態: 乾燥レゴリスとの密な混合、または表面のパッチ … p.8907、p.8909
    {"paper": "Li+ (2018)", "short": "Li18", "method": "NIR spectra", "res_m": 280,
     "depth": {"top": 0.0, "bottom": 0.003, "kind": "approx"},
     "wt": [{"loc": "PSRs", "type": "lower", "v": 30}],
     "form": [(["Haworth", "Shoemaker", "Sverdrup", "Shackleton", "Faustini", "de Gerlache",
                "Rozhdestvenskiy (N)"] + BOTH_POLES, "Surface frost", "evidence")]},

    # Rubanenko, L. (2019). Thick ice deposits in shallow simple craters on the Moon and Mercury.
    #   Nature Geoscience, 12, 597–601.（Author Correction あり。数値への影響は未確認）
    #   URL: https://sciences.ucf.edu/class/wp-content/uploads/sites/23/2019/11/Rubanenko2019.pdf
    #   DOI: 10.1038/s41561-019-0405-8
    #   場所: 緯度 60–90° の単純クレーター（直径 2.5–15 km）。浅くなる傾向は 75°S より極側のみで、北極には無い
    #         （北は厚い氷が無いとは限らない）… p.598。個別クレーターは特定できない … p.600
    #   分解能: LOLA 地形 120 m/画素 … Methods
    #   濃度: 地下の堆積物は ~30–50 wt% の氷 … p.599
    #   深さ: 平均の埋め立て ~10 ± 1 m … p.598。最も濃い氷は「数 m 下 (a few meters)」に埋没 … p.600
    #         （上端 3 m は "a few meters" の仮置き、下端はそれに 10 m を足したもの）
    {"paper": "Rubanenko+ (2019)", "short": "Rubanenko19", "method": "Topography", "res_m": 120,
     "depth": {"top": 3.0, "bottom": 13.0, "kind": "approx"},
     "wt": [{"loc": "S pole craters", "type": "range", "lo": 30, "hi": 50}],
     "form": [(["S polar region"], "Thick ice-rich layer", "evidence"),
              (["S polar region"], "Under dry layer", "consistent"),
              (["N polar region"], "Thick ice-rich layer", "inconclusive")]},

    # Luchsinger, K. M. (2021). Water within a permanently shadowed lunar crater: Further LCROSS modeling and
    #   analysis. Icarus, 354, 114089.
    #   URL: https://arxiv.org/pdf/2009.05080.pdf（記載箇所は arXiv v1 の節・表番号）  DOI: 10.1016/j.icarus.2020.114089
    #   場所: Cabeus の LCROSS 地点 … Abstract、§5.1
    #   分解能: 地上望遠鏡カメラ（Agile）の画素 0.46 km … §2
    #   濃度: 8.2 wt%（レゴリス密度 1.5 g/cm3）、4.3 wt%（3.0 g/cm3）… Abstract、§5.2、Table 6、Table 7
    #   深さ: 乾燥層なしの氷・レゴリス混合層、厚さ 5.8 ± 0.75 m … §5 Table 3、§6
    #   形態: 濃度が深さとともに増えるモデルが最適。最上部 ~1 m には感度がない（§3.4）
    {"paper": "Luchsinger+ (2021)", "short": "Luchsinger21", "method": "LCROSS impact", "res_m": 460,
     "depth": {"top": 0.0, "bottom": 5.8, "kind": "estimate"},
     "wt": [{"loc": "Cabeus", "type": "range", "lo": 4.3, "hi": 8.2}],
     "form": [(["Cabeus"], "Grains in regolith", "evidence"), (["Cabeus"], "Thick ice-rich layer", "consistent")]},

    # Ohtake, M. (2024). Plumes of Water Ice/Gas Mixtures Observed in the Lunar Polar Region.
    #   The Astrophysical Journal, 963, 124.
    #   URL: https://iopscience.iop.org/article/10.3847/1538-4357/ad1be3  DOI: 10.3847/1538-4357/ad1be3
    #   場所: 両極の ±80° 以上、主に永久影の外（南 44 件・北 28 件）… §2.1、§3.2、Fig. 4、Appendix D
    #   分解能: SP の空間分解能 500 m … §2.1
    #   深さ: 地下 ~10 cm（10–20 cm）からの昇華が最も考えやすい … Abstract、§4.2（Fig. 8）、§5
    #   ※§4.4 の ~2.5 wt% は放出されたプルームの値で、レゴリスの濃度ではないため描かない
    {"paper": "Ohtake+ (2024)", "short": "Ohtake24", "method": "NIR spectra", "res_m": 500,
     "depth": {"top": 0.1, "bottom": 0.2, "kind": "estimate"},
     "form": [(BOTH_POLES, "Under dry layer", "consistent")]},

    # Himani, T. (2025). Dielectric and Polarimetric Radar Properties of Suspected Surficial Ice Exposures at the
    #   Lunar South Pole. The Planetary Science Journal, 6(3), 72.
    #   URL: https://repository.tudelft.nl/record/uuid:3e7f7363-3c03-4bc5-9eb9-0d98b3526fe3  DOI: 10.3847/PSJ/adbbe5
    #   場所: 南極の永久影（個別名は未確認のため地域単位）… Abstract
    #   形態: 誘電率の差は M3 の氷検出数と相関せず、表面の滑らかさによる可能性 → 判断不能 … Abstract
    {"paper": "Himani+ (2025)", "short": "Himani25", "method": "Radar",
     "form": [(["S polar region"], "Surface frost", "inconclusive")]},

    # Li, S. (2026). Searching for surficial water ice in lunar permanently shaded regions (PSRs) with ShadowCam.
    #   Science Advances, 12, eaec8211.
    #   URL: https://www.science.org/doi/full/10.1126/sciadv.aec8211  DOI: 10.1126/sciadv.aec8211
    #   場所: ShadowCam が撮影した両極の永久影（個別名は未確認のため地域単位）… Abstract
    #   濃度: 検出限界 20–30 wt% を超える広域の氷は無い（上限値として描画、図では 30）… Abstract、
    #         Results "Determining the detection limit of water ice" 節
    #   形態: 低濃度の広域の氷は否定できず、10 wt% 未満と整合する候補あり … Discussion
    {"paper": "Li+ (2026)", "short": "Li26", "method": "Optical reflectance",
     "wt": [{"loc": "PSRs", "type": "upper", "v": 30}],
     "form": [(BOTH_POLES, "Surface frost", "inconclusive")]},

    # Sinha, R. K. (2026). Subsurface ice in doubly shadowed craters as revealed by Chandrayaan-2 dual frequency
    #   synthetic aperture radar. npj Space Exploration, 2, 22.
    #   URL: https://www.nature.com/articles/s44453-026-00038-9  DOI: 10.1038/s44453-026-00038-9
    #   場所: Faustini・Haworth・Shoemaker 内の二重影クレーター 9 個 … Abstract
    #   形態: 9 個中 4 個で CPR > 1 かつ DOP < 0.13 → 地下の氷による体積散乱と解釈
    #         … Abstract、Results "Radar signatures of doubly shadowed craters" 節と判定表
    #         （陽性 4 個がどのクレーター内かは未確認のため、3 つの母クレーターすべてに付けている）
    #   ※査読前の反論原稿あり（Research Square rs-10440691）。査読前のため図には入れない
    {"paper": "Sinha+ (2026)", "short": "Sinha26", "method": "Radar",
     "form": [(["Faustini", "Haworth", "Shoemaker"], "Thick clean ice", "evidence")]},
]

WT_MARKER = {"value": "o", "lower": "^", "upper": "v", "n/a": "x"}
STATUS_STYLE = {"evidence": dict(marker="o"), "consistent": dict(marker="o", mfc="none"),
                "not detected": dict(marker="x"), "inconclusive": dict(marker="$?$")}
DEPTH_LS = {"estimate": "-", "approx": "--", "not detected": ":"}
Y_SURF, Y_DEEP = 1e-4, 30.0  # 深さ軸の上端（地表 0 m の代わり）と下端 (m)


def add_legends(ax, style_handles=None):
    """右側に、上は手法の色、下は記号の凡例を置く。"""
    ax.add_artist(ax.legend(handles=[Line2D([], [], color=c, marker="s", ls="none", ms=12, label=m)
                                     for m, c in METHOD_COLORS.items()],
                            fontsize=14, loc="upper left", bbox_to_anchor=(1.0, 1.0)))
    if style_handles:
        ax.legend(handles=style_handles, fontsize=14, loc="lower left", bbox_to_anchor=(1.0, 0.0))


def finish(ax, title, ylabel, xlabels):
    ax.set_title(title, fontsize=18)
    ax.set_ylabel(ylabel, fontsize=18)
    ax.set_xticks(range(len(xlabels)))
    ax.set_xticklabels(xlabels, rotation=60, ha="right")
    ax.set_xlim(-0.5, len(xlabels) - 0.5)
    ax.tick_params(labelsize=14)


def draw_resolution(ax):
    for i, e in enumerate(data):
        if "res_m" in e:
            ax.plot(i, e["res_m"], "o", color=METHOD_COLORS[e["method"]], ms=11)
    ax.set_yscale("log")
    ax.set_ylim(10, 1e6)
    ax.grid(alpha=0.4)
    finish(ax, "Spatial resolution", "Resolution (m)", [e["paper"] for e in data])
    add_legends(ax)


def draw_depth(ax):
    for i, e in enumerate(data):
        d, c = e.get("depth"), METHOD_COLORS[e["method"]]
        if d is None:
            continue
        top, bottom = max(d["top"], Y_SURF), d["bottom"] if d["bottom"] is not None else Y_DEEP
        ax.plot([i, i], [top, bottom], DEPTH_LS[d["kind"]], color=c, lw=4)
        if d["bottom"] is None:
            ax.plot(i, Y_DEEP * 0.8, "v", color=c, ms=12)
    ax.set_yscale("log")
    ax.set_ylim(Y_DEEP, Y_SURF)
    ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1, 10])
    ax.set_yticklabels(["0", "0.001", "0.01", "0.1", "1", "10"])
    ax.grid(alpha=0.4)
    finish(ax, "Depth", "Depth (m)", [e["paper"] for e in data])
    add_legends(ax, [Line2D([], [], color="k", ls=ls, lw=3, label=k) for k, ls in DEPTH_LS.items()])


def draw_concentration(ax):
    items = [(e, w) for e in data for w in e.get("wt", [])]
    for i, (e, w) in enumerate(items):
        c = METHOD_COLORS[e["method"]]
        if w["type"] == "value" and w["err"] is not None:
            ax.errorbar(i, w["v"], yerr=[[w["err"][0]], [w["err"][1]]], fmt="o", color=c, capsize=5, ms=9)
        elif w["type"] == "range":
            ax.plot([i, i], [w["lo"], w["hi"]], "-_", color=c, lw=3, ms=16)
        elif w["type"] == "n/a":
            ax.plot(i, 0.15, "x", color=c, ms=12, mew=2)
        else:
            ax.plot(i, w["v"], WT_MARKER[w["type"]], color=c, ms=11)
    ax.set_yscale("log")
    ax.set_ylim(0.1, 100)
    ax.grid(alpha=0.4)
    finish(ax, "Concentration", "Water ice (wt%)", [f'{e["paper"]}\n{w["loc"]}' for e, w in items])
    add_legends(ax, [Line2D([], [], color="k", marker=m, ls="none", ms=10, label=l)
                     for m, l in [("o", "Value"), ("_", "Range"), ("^", "Lower limit"),
                                  ("v", "Upper limit"), ("x", "Not constrained")]])


def draw_form_site(ax):
    cells = {}  # (場所, 形態) → [(文献, 判定), ...]
    for e in data:
        for sites, form, status in e.get("form", []):
            for s in sites:
                cells.setdefault((s, form), []).append((e, status))
    for (s, form), items in cells.items():
        x, y0 = SITES.index(s), FORMS.index(form)
        for k, (e, status) in enumerate(items):
            y = y0 + (k - (len(items) - 1) / 2) * 0.22
            ax.plot(x - 0.38, y, color=METHOD_COLORS[e["method"]], ms=10, mew=2, ls="none", **STATUS_STYLE[status])
            ax.text(x - 0.3, y, e["short"], va="center", fontsize=14)
    for b in range(len(SITES) + 1):
        ax.axvline(b - 0.5, color="lightgray", lw=1)
    for b in range(len(FORMS) + 1):
        ax.axhline(b - 0.5, color="lightgray", lw=1)
    ax.axvline(SITES.index("S polar region") - 0.5, color="dimgray", lw=2)  # 左：クレーター、右：地域
    ax.set_yticks(range(len(FORMS)))
    ax.set_yticklabels(FORMS)
    ax.set_ylim(len(FORMS) - 0.5, -0.5)
    finish(ax, "Form vs. site", "", SITES)
    add_legends(ax, [Line2D([], [], color="k", ls="none", ms=12, mew=2, label=k, **s)
                     for k, s in STATUS_STYLE.items()])


def output(name, panels, sharex):
    """パネルを縦に並べた図と、各パネル単独の図を保存する。"""
    def save(fig, fname):
        fig.tight_layout()
        legends = [c for ax in fig.axes for c in ax.get_children() if isinstance(c, Legend)]
        fig.savefig(os.path.join(output_dir, fname + ".png"), dpi=150, bbox_inches="tight", bbox_extra_artists=legends)
        plt.close(fig)

    fig, axes = plt.subplots(len(panels), 1, figsize=(22, 9 * len(panels)), sharex=sharex)
    for ax, (_, draw) in zip(axes, panels):
        draw(ax)
    save(fig, name)
    for pname, draw in panels:
        fig, ax = plt.subplots(figsize=(22, 10))
        draw(ax)
        save(fig, f"{name}_{pname}")


output_dir = "/Volumes/gprMax_water_ice/test_programs_output/water_ice_obs_summary"
os.makedirs(output_dir, exist_ok=True)
output("instrument_summary", [("resolution", draw_resolution), ("depth", draw_depth)], sharex=True)
output("results_summary", [("concentration", draw_concentration), ("form_site", draw_form_site)], sharex=False)