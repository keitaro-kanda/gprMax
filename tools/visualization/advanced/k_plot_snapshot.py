#!/usr/bin/env python3
"""gprMax のスナップショット（.vti）を地形に重ねて動画にする。

入力は input() で与える：geometry.vti のパス、スナップショットの時間間隔、拡大範囲、色の範囲、
電場プロファイルの図を作るか、並列処理のプロセス数。
同じフォルダの *_snaps フォルダから snapshot<番号>.vti を読み、
<geometry.vti のフォルダ>/snapshot.../ にフレーム画像（PNG）と動画（MP4）を書く。

出力
    snapshot_frames/frame_XXX.png, snapshot_animation.mp4
        スナップショットのみ（従来の図）
    snapshot_profile_frames/frame_XXX.png, snapshot_profile_animation.mp4（プロファイルの図を作る場合）
        左：スナップショット。測線（x 方向の中心、拡大時は拡大範囲の中心）を黒の点線で示す。
        右：測線上の規格化 Ez（横軸）と Y（縦軸、左と共通）。背景に測線上の媒質を左と同じ色で塗る。
            スナップショットの色の範囲は固定。右パネルの横軸の範囲 ±L は、表示している範囲の |Ez| の
            最大値に合わせて 1-2-5 の階段（1, 0.5, 0.2, 0.1, 0.05, ...）で変える。L は横軸の目盛りで読む。
            原稿では縮小して並べるので、文字を共通ルールの PROFILE_FONT_SCALE 倍にする（図の大きさは同じ）。

地形の表示
    材料を「空気 / レゴリス / 氷層 / 岩石」の 4 種類に分けて塗り、その境界だけを線で描く。
    材料名は geometry.vti の末尾の <gprMax> ブロックから読む。
      空気   : free_space
      氷層   : 名前が _pore / _excess で終わる材料
      岩石   : rock
      レゴリス: それ以外
    Level 6 は密度ごとに材料が分かれていて数千種類あるため、材料ごとの境界は描かない。

スナップショットの格子
    スナップショットの間隔（#snapshot の dx dy）は地形の格子と違ってよい。
    Ez はスナップショット自身の格子で描く。

座標
    横軸はアンテナからの水平距離（x - x_antenna）、縦軸は地表面からの深さ（y_surface - y、下向きが正）。
    x_antenna は同じフォルダの .in の #hertzian_dipole から、y_surface はアンテナの真下で最も上にある
    空気以外のセルの上端から読み、実行時に確認する（Enter でそのまま、数値を入れれば変更）。
    拡大範囲もこの座標で入力する。

時刻
    snapshot<n>.vti の時刻を n × (入力した時間間隔) とする（Ascan.in の書き方と同じ）。

速さのための工夫
    ・VTI の値は、格子の点数・原点・間隔から直接 2 次元に並べる（座標の配列を作らない）。
    ・フレームは PNG を 1 回だけ描き、動画はその PNG から ffmpeg で作る（動画は VIDEO_DPI 相当に縮める）。
    ・フレームの読み込みと描画を複数のプロセスで並列に行う。
"""
import glob
import multiprocessing as mp
import os
import re
import subprocess
import time
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import numpy as np                               # noqa: E402
import matplotlib.pyplot as plt                  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from matplotlib.ticker import FormatStrFormatter  # noqa: E402
import mpl_toolkits.axes_grid1 as axgrid1        # noqa: E402
from vtkmodules.vtkIOXML import vtkXMLImageDataReader  # noqa: E402
from vtkmodules.util.numpy_support import vtk_to_numpy  # noqa: E402

# 図の共通ルール
#   文字の大きさ：タイトル・軸ラベル 18、目盛り・凡例・図中の文字 14
#   グリッド線：特に意図がない限り全パネルに付ける（破線 '--'、alpha 0.3）
#   補助目盛り（minor ticks）：全パネルで表示する
LABEL_PT, TICK_PT = 18, 14
plt.rcParams.update({'axes.titlesize': LABEL_PT, 'axes.labelsize': LABEL_PT, 'figure.titlesize': LABEL_PT,
                     'xtick.labelsize': TICK_PT, 'ytick.labelsize': TICK_PT, 'legend.fontsize': TICK_PT,
                     'font.size': TICK_PT,
                     'axes.grid': True, 'axes.grid.which': 'major', 'axes.axisbelow': 'line',
                     'grid.linestyle': '--', 'grid.alpha': 0.3,
                     'xtick.minor.visible': True, 'ytick.minor.visible': True})

DEFAULT_VRANGE = 0.03          # Ez の色の範囲（最大値で割った値の ±）
EZ_FIELD = 'E-field'
FPS = 10
FRAME_DPI = 300                # フレームの PNG
VIDEO_DPI = 120                # 動画（PNG を縮めて作る）
FIG_HEIGHT_IN = 8.0
PROFILE_FONT_SCALE = 1.5       # プロファイルの図（原稿の図 4、6）の文字の倍率（18 → 27 pt、14 → 21 pt）
PROFILE_SIZE = '35%'           # 右パネルの幅（スナップショットのパネルに対する割合）
# 右パネルの横軸の範囲（±L）。L はフレームごとに次の値から選ぶ（1-2-5 の階段）
PROFILE_LEVELS = sorted(m * 10.0 ** e for e in range(-3, 3) for m in (1, 2, 5))   # 下限 0.001（ノイズまで拡大しない）
PROFILE_FILL = 0.9             # 表示範囲の中の |Ez| の最大値が、L の 90% 以下になる最小の L を選ぶ
PROFILE_HOLD = FPS             # 先の HOLD フレーム（1 秒）の最大値で L を決める（細かく上下しないように）

CATEGORIES = ('air', 'regolith', 'ice', 'rock')
CATEGORY_COLORS = ('white', '0.70', '0.50', '0.15')
CAT_CMAP = ListedColormap(CATEGORY_COLORS)
CAT_NORM = BoundaryNorm(np.arange(-0.5, len(CATEGORIES)), len(CATEGORIES))


# =============================================================================
# 読み込み
# =============================================================================
def read_vti_image(filename):
    """VTI を読み、vtkImageData を返す。"""
    reader = vtkXMLImageDataReader()
    reader.SetFileName(filename)
    reader.Update()
    return reader.GetOutput()


def read_vti_image_safe(filename):
    """読めたかどうか、vtkImageData、エラー文を返す。"""
    try:
        output = read_vti_image(filename)
        if output is None or output.GetNumberOfPoints() == 0:
            return False, None, 'VTK reader returned empty data'
        return True, output, None
    except Exception as e:                       # noqa: BLE001
        return False, None, str(e)


def slice2d(img, field_name, target_z=0.0):
    """target_z に最も近い面の値を 2 次元配列 [y, x] で返す（3 成分なら z 成分）。
    戻り値: 値 [y, x]、x、y、セル幅 (dx, dy)。セルの値ならセルの中心の座標。
    座標の配列は作らず、格子の点数・原点・間隔から直接並べる（VTK は x が最も速く変わる順）。"""
    nx, ny, nz = img.GetDimensions()
    ox, oy, oz = img.GetOrigin()
    dx, dy, dz = img.GetSpacing()
    array = img.GetPointData().GetArray(field_name)
    if array is None:
        array = img.GetCellData().GetArray(field_name)
        if array is None:
            raise KeyError(f"Field '{field_name}' not found.")
        nx, ny, nz = max(nx - 1, 1), max(ny - 1, 1), max(nz - 1, 1)
        ox, oy, oz = ox + dx / 2, oy + dy / 2, oz + dz / 2
    v = vtk_to_numpy(array).reshape(nz, ny, nx, -1)
    k = int(np.argmin(np.abs(oz + dz * np.arange(nz) - target_z)))
    v = v[k, :, :, 2] if v.shape[-1] >= 3 else v[k, :, :, 0]
    return v, ox + dx * np.arange(nx), oy + dy * np.arange(ny), (dx, dy)


def material_names(path):
    """geometry.vti の末尾の <gprMax> ブロックから {番号: 名前} を読む（無ければ空）。"""
    with open(path, 'rb') as fh:
        raw = fh.read()
    i = raw.rfind(b'</VTKFile>')
    if i < 0:
        return {}
    m = re.search(r'<gprMax>.*</gprMax>', raw[i:].decode('utf-8', errors='replace'), re.S)
    if not m:
        return {}
    out = {}
    for el in ET.fromstring(m.group(0)).findall('Material'):
        out[int(el.text)] = re.sub(r'\{[^}]*\}$', '', el.attrib['name'])   # 読み込み時の {ファイル名} を外す
    return out


def categorize(ids, names):
    """材料番号の配列 → 0 空気 / 1 レゴリス / 2 氷層 / 3 岩石。"""
    cat = np.ones(ids.shape, dtype=np.int8)
    if not names:                                # 名前が無ければ gprMax の既定（1 = free_space）
        cat[ids == 1] = 0
        return cat
    for k, nm in names.items():
        if nm in ('free_space', 'pec'):
            c = 0
        elif nm.endswith('_pore') or nm.endswith('_excess'):
            c = 2
        elif nm == 'rock':
            c = 3
        else:
            continue
        cat[ids == k] = c
    return cat


def extent_view(xs, ds, d):
    """セルの外縁までの範囲 [m]（imshow の extent、origin='lower'）。
    xs: アンテナからの水平距離（増加）、ds: 深さ（行の順に減少。0 行目が最も深い）。"""
    return [xs[0] - d[0] / 2, xs[-1] + d[0] / 2, ds[0] + d[1] / 2, ds[-1] - d[1] / 2]


def detect_antenna_x(folder):
    """同じフォルダの .in の #hertzian_dipole の x [m]（計算領域の座標）。見つからなければ None。"""
    for path in sorted(glob.glob(os.path.join(folder, '*.in'))):
        with open(path, errors='replace') as fh:
            for line in fh:
                if line.strip().startswith('#hertzian_dipole:'):
                    return float(line.split(':', 1)[1].split()[1]), path
    return None, None


def detect_surface_y(cat, xs, ys, d, x0):
    """x0 の真下で、最も上にある空気以外のセルの上端の y [m]（計算領域の座標）。"""
    nonair = np.flatnonzero(cat[:, int(np.argmin(np.abs(xs - x0)))] != 0)
    return float(ys[nonair.max()] + d[1] / 2) if nonair.size else float(ys[-1] + d[1] / 2)


def ask_float(prompt, default):
    ans = input(f'{prompt} Default: {default:.4f} (Enter = default): ').strip()
    return float(ans) if ans else default


def snap_number(path):
    return int(os.path.splitext(os.path.basename(path))[0].replace('snapshot', ''))


# =============================================================================
# 図
# =============================================================================
def make_figure(cfg, with_profile):
    """図を 1 枚作る。戻り値は、フレームごとに書き換える部品の辞書。"""
    vr = cfg['vrange']
    width = cfg['width']
    if with_profile:      # 左パネル + カラーバー + 右パネル（35%）と間隔 1.4 in が、既定の余白の内側に収まる幅
        figsize = ((0.77 * width * 1.38 + 1.4) / 0.775 + 0.3, FIG_HEIGHT_IN)
    else:
        figsize = (width + 1.5, FIG_HEIGHT_IN)
    scale = PROFILE_FONT_SCALE if with_profile else 1.0
    label_pt, tick_pt = LABEL_PT * scale, TICK_PT * scale
    fig, ax = plt.subplots(figsize=figsize, dpi=VIDEO_DPI)
    ax.set_aspect('equal', 'box')
    # 計算モデルの図（図 1）と同じ表記。プロファイルの図は文字が大きいので 2 行に分け、下の余白を広げる
    xlabel = 'Horizontal distance from antenna (m)'
    if with_profile:
        xlabel = 'Horizontal distance\nfrom antenna (m)'
        fig.subplots_adjust(bottom=0.20)
    ax.set_xlabel(xlabel, fontsize=label_pt)
    ax.set_ylabel('Depth below surface (m)', fontsize=label_pt)
    ax.tick_params(labelsize=tick_pt)

    ax.imshow(cfg['geom_grid'], extent=cfg['gext'], origin='lower', cmap=CAT_CMAP, norm=CAT_NORM,
              interpolation='nearest', zorder=0)
    ax.contour(cfg['gxs'], cfg['gds'][::-1], cfg['geom_grid'][::-1], levels=[0.5, 1.5, 2.5],
               colors='k', linewidths=0.8, zorder=1)
    ez_im = ax.imshow(np.zeros((cfg['sds'].size, cfg['sxs'].size)), extent=cfg['sext'], origin='lower',
                      cmap='seismic', vmin=-vr, vmax=vr, alpha=0.6, interpolation='nearest', zorder=2)

    divider = axgrid1.make_axes_locatable(ax)
    cax = divider.append_axes('right', size='3%', pad=0.1)
    cbar = plt.colorbar(ez_im, cax=cax, ticks=[-vr, 0.0, vr])
    cbar.ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    cbar.set_label('Normalized Ez', fontsize=label_pt)
    cbar.ax.tick_params(labelsize=tick_pt)
    cbar.ax.grid(False)
    parts = dict(fig=fig, ax=ax, ez_im=ez_im, line=None)

    if with_profile:
        x_line = cfg['sxs'][cfg['ic']]
        ax.axvline(x_line, color='k', ls=':', lw=1.5, zorder=3)          # 測線
        pax = divider.append_axes('right', size=PROFILE_SIZE, pad=1.3 * scale, sharey=ax)
        # 背景: 測線上の媒質（左と同じ色）と、その境界。横軸の範囲が変わっても全幅を塗る（axhspan）
        col = cfg['geom_grid'][:, cfg['gic']]
        gds = cfg['gds']
        cuts = np.flatnonzero(np.diff(col) != 0)
        bounds = np.r_[cfg['gext'][2], 0.5 * (gds[cuts] + gds[cuts + 1]), cfg['gext'][3]]
        for k, c in enumerate(np.r_[col[cuts], col[-1]]):
            pax.axhspan(bounds[k], bounds[k + 1], color=CATEGORY_COLORS[c], lw=0, zorder=0)
        for y in bounds[1:-1]:
            pax.axhline(y, color='k', lw=0.8, zorder=1)
        pax.axvline(0.0, color='0.5', lw=0.8, zorder=1)
        line, = pax.plot(np.zeros(cfg['sds'].size), cfg['sds'], color='r', lw=1.2, zorder=3)
        pax.xaxis.set_major_formatter(FormatStrFormatter('%g'))
        pax.set_xlabel('Normalized Ez', fontsize=label_pt)
        pax.tick_params(labelleft=False, labelsize=tick_pt)
        parts.update(line=line, pax=pax)

    if cfg['zoom'] is not None:                  # imshow が範囲を変えるので最後に決める
        x_min, x_max, d_min, d_max = cfg['zoom']
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(d_max, d_min)                # 深さは下向きが正
    return parts


def draw_frame(parts, grid, sext, title, path, profile=None):
    """1 フレームを描いて PNG に保存する。profile = (測線上の Ez, 横軸の範囲 L)"""
    parts['ez_im'].set_data(grid)
    parts['ez_im'].set_extent(sext)
    if profile is not None:
        col, level = profile
        parts['line'].set_xdata(col)
        parts['pax'].set_xlim(-level, level)
        parts['pax'].set_xticks([-level, 0.0, level])
        parts['fig'].suptitle(title, fontsize=LABEL_PT * PROFILE_FONT_SCALE)
    else:
        parts['ax'].set_title(title)
    parts['fig'].savefig(path, dpi=FRAME_DPI)


def profile_levels(peaks):
    """フレームごとの横軸の範囲 L。
    L は、そのフレームから先 PROFILE_HOLD フレームの最大値を PROFILE_FILL で割った値以上の、最小の段。
    先の最大値で決めるので、線が枠からはみ出さず、段が細かく上下しない。"""
    peaks = np.asarray(peaks, float)
    return [next((v for v in PROFILE_LEVELS if v >= peaks[i:i + PROFILE_HOLD].max() / PROFILE_FILL),
                 PROFILE_LEVELS[-1]) for i in range(peaks.size)]


# =============================================================================
# 並列処理（プロセスごとに図を作り、フレームを描く）
# =============================================================================
_W = {}


def _init_worker(cfg):
    _W['cfg'] = cfg
    _W['plain'] = make_figure(cfg, with_profile=False)
    _W['profile'] = make_figure(cfg, with_profile=True) if cfg['do_profile'] else None


def _load(i):
    """i 番目のスナップショットの規格化 Ez [y, x]、範囲、測線上の Ez。"""
    cfg = _W['cfg']
    path = cfg['snap_paths'][i]
    ok, img, msg = read_vti_image_safe(path)
    if not ok:
        raise RuntimeError(f'Failed to load snapshot file {path}: {msg}')
    grid, xs, ys, d = slice2d(img, EZ_FIELD)
    grid = grid / cfg['max_abs']
    xs, ds = xs - cfg['x_antenna'], cfg['y_surface'] - ys
    col = grid[:, int(np.argmin(np.abs(xs - cfg['x_center'])))]   # 格子が違うファイルにも対応
    return grid, extent_view(xs, ds, d), col, ds


def _peak(i):
    """測線上の |Ez| の最大値（表示している深さの範囲だけ）。横軸の範囲を決めるために使う。"""
    _, _, col, ds = _load(i)
    lo, hi = _W['cfg']['depth_range']
    m = (ds >= lo) & (ds <= hi)
    return float(np.abs(col[m]).max()) if m.any() else 0.0


def _render(task):
    """i 番目のスナップショットを読み、図を描く。task = (i, 横軸の範囲 L)"""
    i, level = task
    cfg = _W['cfg']
    grid, sext, col, _ = _load(i)
    title = f'Time = {snap_number(cfg["snap_paths"][i]) * cfg["dt_ns"]:.3f} ns'
    name = f'frame_{i + 1:03d}.png'
    draw_frame(_W['plain'], grid, sext, title, os.path.join(cfg['frame_dir'], name))
    if _W['profile'] is not None:
        draw_frame(_W['profile'], grid, sext, title, os.path.join(cfg['profile_dir'], name),
                   (col, level))
    return i


def make_video(frame_dir, video_path):
    """PNG の連番から MP4 を作る（VIDEO_DPI 相当に縮める。幅と高さは偶数にそろえる）。"""
    s = VIDEO_DPI / FRAME_DPI
    ffmpeg = plt.rcParams['animation.ffmpeg_path']
    cmd = [ffmpeg, '-y', '-loglevel', 'error', '-framerate', str(FPS),
           '-i', os.path.join(frame_dir, 'frame_%03d.png'),
           '-vf', f'scale=trunc(iw*{s}/2)*2:trunc(ih*{s}/2)*2',
           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-metadata', 'artist=gprMax', video_path]
    subprocess.run(cmd, check=True)


# =============================================================================
# 本体
# =============================================================================
def main():
    print('[INFO] Starting k_plot_snapshot...')
    geometry_path = input('Enter path to geometry.vti: ').strip()
    if not os.path.isfile(geometry_path):
        raise FileNotFoundError(f'Cannot find file: {geometry_path}')
    parent_dir = os.path.dirname(geometry_path)

    dt_ns = float(input('Enter time step between snapshots [ns]: ').strip())

    do_zoom = input('Generate zoomed plot? (y/n): ').strip().lower() == 'y'
    zoom = None
    if do_zoom:
        x_min = float(input('Enter zoom min of horizontal distance from antenna [m]: ').strip())
        x_max = float(input('Enter zoom max of horizontal distance from antenna [m]: ').strip())
        d_min = float(input('Enter zoom min of depth below surface [m] (above surface < 0): ').strip())
        d_max = float(input('Enter zoom max of depth below surface [m]: ').strip())
        zoom = (x_min, x_max, d_min, d_max)

    ans = input(f'Change Ez color range? Default: {DEFAULT_VRANGE}. (y/n, Enter = n): ').strip().lower()
    if ans == 'y':
        vrange = float(input('Enter max absolute value for Ez color range: ').strip())
    else:
        if ans not in ('', 'n'):
            print('[WARNING] Invalid input. Using default color range.')
        vrange = DEFAULT_VRANGE
    print(f'[INFO] Ez color range: ±{vrange}')

    do_profile = input('Generate profile plot? (y/n): ').strip().lower() == 'y'

    n_default = max((os.cpu_count() or 2) - 1, 1)
    ans = input(f'Number of worker processes? Default: {n_default} (Enter = default): ').strip()
    n_workers = int(ans) if ans else n_default

    snap_dirs = [d for d in os.listdir(parent_dir) if d.endswith('_snaps')]
    if len(snap_dirs) == 1:
        snap_dir = os.path.join(parent_dir, snap_dirs[0])
    else:
        snap_dir = input('Enter snapshot directory: ').strip()
    if not os.path.isdir(snap_dir):
        raise FileNotFoundError(f'Snap dir not found: {snap_dir}')
    print(f'[INFO] Snapshot directory: {snap_dir}')

    output_dir = os.path.join(parent_dir, 'snapshot')
    if do_zoom:
        output_dir = os.path.join(output_dir, f'zoom{x_min}_{x_max}_{d_min}_{d_max}')
    output_dir = output_dir + f'_vrange{vrange}'
    frame_dir = os.path.join(output_dir, 'snapshot_frames')
    profile_dir = os.path.join(output_dir, 'snapshot_profile_frames')
    os.makedirs(frame_dir, exist_ok=True)
    if do_profile:
        os.makedirs(profile_dir, exist_ok=True)

    # --- 地形 ----------------------------------------------------------------
    print('[INFO] Reading geometry...')
    geom_img = read_vti_image(geometry_path)
    arrs = geom_img.GetCellData() if geom_img.GetCellData().GetNumberOfArrays() else geom_img.GetPointData()
    if arrs.GetNumberOfArrays() == 0:
        raise RuntimeError('No data in geometry.vti')
    geom_ids, gxs, gys, gd = slice2d(geom_img, arrs.GetArrayName(0))
    names = material_names(geometry_path)
    geom_grid = categorize(geom_ids.astype(int), names)
    present = [CATEGORIES[c] for c in np.unique(geom_grid)]
    print(f'[INFO] Geometry {gxs.size} x {gys.size} cells, {len(names)} materials -> {present}')

    # 座標の基準: アンテナの x と、その真下の地表面の y（計算領域の座標）
    x_ant, in_path = detect_antenna_x(parent_dir)
    if x_ant is None:
        x_ant = float(0.5 * (gxs[0] + gxs[-1]))
        print('[WARNING] #hertzian_dipole not found in *.in; using the center of the domain.')
    else:
        print(f'[INFO] Antenna x from {os.path.basename(in_path)}')
    x_ant = ask_float('Antenna x in the model [m]?', x_ant)
    y_surf = ask_float('Surface y in the model [m]?', detect_surface_y(geom_grid, gxs, gys, gd, x_ant))
    gxs, gds = gxs - x_ant, y_surf - gys          # 以降はアンテナからの水平距離と深さ

    # --- スナップショット ------------------------------------------------------
    snap_paths = sorted(glob.glob(os.path.join(snap_dir, 'snapshot*.vti')), key=snap_number)
    print(f'[INFO] Found {len(snap_paths)} snapshot files.')
    if not snap_paths:
        raise FileNotFoundError('No snapshot*.vti found.')

    sizes = np.array([os.path.getsize(p) for p in snap_paths], dtype=float)
    for p, s in zip(snap_paths, sizes):
        if s == 0 or s < sizes.mean() - 2 * sizes.std():
            print(f'  [WARNING] {os.path.basename(p)} has unusual size: {int(s)} bytes '
                  f'(avg {sizes.mean():.0f})')

    # 正規化の最大値（先頭 20 枚）
    max_abs, failed = 0.0, []
    for idx, path in enumerate(snap_paths[:20], start=1):
        ok, img, msg = read_vti_image_safe(path)
        if not ok:
            failed.append((idx, path, msg))
            continue
        try:
            vals, _, _, _ = slice2d(img, EZ_FIELD)
            if vals.size:
                max_abs = max(max_abs, float(np.abs(vals).max()))
        except Exception as e:                   # noqa: BLE001
            failed.append((idx, path, str(e)))

    if failed:
        print(f'\n[ERROR] {len(failed)} frame(s) failed to load:')
        for idx, path, msg in failed:
            print(f'  Frame {idx}: {os.path.basename(path)} - {msg}')
        print('Options:\n  1. Stop here (recommended)\n  2. Process only frames before the first error'
              '\n  3. Skip failed frames (time gaps)\n  4. Abort')
        choice = input('Enter choice (1-4): ').strip()
        if choice == '2':
            snap_paths = snap_paths[:min(f[0] for f in failed) - 1]
        elif choice == '3':
            bad = {f[1] for f in failed}
            snap_paths = [p for p in snap_paths if p not in bad]
        else:
            print('[INFO] Stopped.')
            return

    if max_abs == 0.0:
        raise RuntimeError('No Ez data found in first 20 frames.')
    print(f'[INFO] max_abs for normalization: {max_abs:.3e}')

    # Ez の格子はスナップショット自身のもの（地形の格子と違ってよい）
    ok, img0, msg = read_vti_image_safe(snap_paths[0])
    if not ok:
        raise RuntimeError(f'Failed to load {snap_paths[0]}: {msg}')
    _, sxs, sys_, sd = slice2d(img0, EZ_FIELD)
    print(f'[INFO] Snapshot grid {sxs.size} x {sys_.size} cells, spacing {sd[0]*100:.2f} cm')

    sxs, sds = sxs - x_ant, y_surf - sys_
    # 測線: 水平方向の中心（拡大時は拡大範囲の中心）に最も近い格子の列
    gext = extent_view(gxs, gds, gd)
    x_center = 0.5 * (x_min + x_max) if do_zoom else 0.5 * (gext[0] + gext[1])
    if do_profile:
        print(f'[INFO] Profile line at {sxs[int(np.argmin(np.abs(sxs - x_center)))]:.3f} m from antenna')

    width = FIG_HEIGHT_IN * (gxs.max() - gxs.min()) / (gds.max() - gds.min())
    if do_zoom:
        width = FIG_HEIGHT_IN * (x_max - x_min) / (d_max - d_min)
    cfg = dict(vrange=vrange, width=width, zoom=zoom, dt_ns=dt_ns, max_abs=max_abs,
               x_antenna=x_ant, y_surface=y_surf,
               geom_grid=geom_grid, gxs=gxs, gds=gds, gext=gext,
               sxs=sxs, sds=sds, sext=extent_view(sxs, sds, sd),
               ic=int(np.argmin(np.abs(sxs - x_center))), gic=int(np.argmin(np.abs(gxs - x_center))),
               x_center=x_center, do_profile=do_profile, snap_paths=snap_paths,
               depth_range=(d_min, d_max) if do_zoom else (gext[3], gext[2]),
               frame_dir=frame_dir, profile_dir=profile_dir)

    # --- フレーム（並列） --------------------------------------------------------
    n = len(snap_paths)
    print(f'[INFO] Rendering {n} frames with {n_workers} process(es)...')
    t0 = time.time()
    pool = mp.Pool(n_workers, initializer=_init_worker, initargs=(cfg,)) if n_workers > 1 else None
    if pool is None:
        _init_worker(cfg)
    try:
        levels = [None] * n
        if do_profile:                           # 横軸の範囲を決めるため、先に測線上の最大値だけを読む
            peaks = list(pool.imap(_peak, range(n)) if pool else map(_peak, range(n)))
            levels = profile_levels(peaks)
            steps = [i for i in range(n) if i == 0 or levels[i] != levels[i - 1]]
            print('[INFO] Profile range: ' + ' -> '.join(
                f'±{levels[i]:g} ({snap_number(snap_paths[i]) * dt_ns:.1f} ns)' for i in steps))
        tasks = list(zip(range(n), levels))
        for k, _ in enumerate(pool.imap_unordered(_render, tasks) if pool else map(_render, tasks), start=1):
            print(f'[INFO] Saved frame {k}/{n}')
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    print(f'[INFO] Frames done in {time.time() - t0:.1f} s')

    # --- 動画 ----------------------------------------------------------------
    make_video(frame_dir, os.path.join(output_dir, 'snapshot_animation.mp4'))
    print(f'[INFO] Saved animation to {os.path.join(output_dir, "snapshot_animation.mp4")}')
    if do_profile:
        make_video(profile_dir, os.path.join(output_dir, 'snapshot_profile_animation.mp4'))
        print(f'[INFO] Saved animation to {os.path.join(output_dir, "snapshot_profile_animation.mp4")}')
    print(f'[INFO] Total {time.time() - t0:.1f} s')


if __name__ == '__main__':
    main()