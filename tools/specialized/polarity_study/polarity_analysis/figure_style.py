"""
figure_style.py
===============

全ての図に共通するフォントサイズの規則（マスタールール）。
図を描くスクリプトは、最初に apply() を呼ぶ。個々の図で fontsize を直接指定しないこと。

  タイトル、軸ラベル、カラーバーのラベル : 18
  目盛り、凡例、図中の文字              : 14

文字が大きいので、タイトルと凡例には最低限の情報（線の意味や名称）だけを書く。

色は、本文やキャプションで呼びやすい名前の色（white、light brown、dark gray、
blue、red など）あるいは matplotlib の既定色を使う。
"""
FS_TITLE = 18
FS_LABEL = 18
FS_TICK = 14
FS_LEGEND = 14
FS_TEXT = 14


def apply() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": FS_TEXT,
        "axes.titlesize": FS_TITLE,
        "axes.labelsize": FS_LABEL,
        "figure.titlesize": FS_TITLE,
        "xtick.labelsize": FS_TICK,
        "ytick.labelsize": FS_TICK,
        "legend.fontsize": FS_LEGEND,
        "legend.title_fontsize": FS_LEGEND,
        "figure.dpi": 100,
    })