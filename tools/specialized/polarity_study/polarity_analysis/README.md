# 極性判定と結果のまとめ（polarity_v01 の解析）

原稿 2.5 節の手順で、全ケースの上面・底面のエコーの極性を判定し、まとめの図を描く。
`generate_polarity_inputs.py` が作ったキャンペーンフォルダ（`polarity_v01`）を読む。
必要なもの: Python 3、numpy、h5py、matplotlib（gprMax を入れた環境でよい）。`waveguide_phase.py` と `waveguide_profile.py` は scipy も使う。

## ファイル

| ファイル | 役割 |
|---|---|
| `analyze_polarity.py` | 段階 1。.out を読んで判定し、csv とケースごとの A-scan 図を出す。設定はファイル先頭の `[EDIT HERE]` |
| `plot_polarity_maps.py` | 段階 2。csv だけを読み、まとめの図を描く（数秒） |
| `polarity_core.py` | 判定の計算（送信波形の切り出し、規格化相互相関、分類） |
| `ask_input.py` | 各スクリプトの選択肢を実行時に input() で尋ねる小さな関数 |
| `overlap_custom.json` | `echo_overlap_test.py` で合成波形を描く a と Δt の指定（a ごとのグループ） |
| `corner_delay_map.py` | 底面エコーと角エコーの遅れ時間差 Δt のマップと、空洞の Type の予想（考察 4.1 節） |
| `echo_overlap_fit.py` | 空洞の底面エコーに二つの波の重ね合わせを当てはめ、Δt と a を読み取って時間差モデルと比べる（考察 4.1 節） |
| `waveguide_phase.py` | エコーの位相の推定と、導波路モデルとの比較（考察：導波路の検証 (a)） |
| `waveguide_profile.py` | スナップショットから、反射体の中を下向きに進む波の横方向の分布を求め、導波路のモードと比べる（考察：導波路の検証 (d)） |
| `size_comparison_map.py` | 極性の予想マップに、文献の空洞・岩塊の幅と高さを重ねる（考察 4.3 節） |

## 使い方

どのスクリプトも引数なしで実行する。選択肢は実行時に順に尋ねる（`[ ]` の中が既定値。Enter だけで既定値）。

```bash
python analyze_polarity.py      # 段階 1（全 334 ケース。A-scan 図込みで数分。1 ケース 1 行で進捗と残り時間を表示）
python plot_polarity_maps.py    # 段階 2
```

**段階 1 で尋ねること**
1. キャンペーンフォルダ（既定は先頭の `CAMPAIGN_DIR`）
2. 解析名（既定は `ANALYSIS_NAME`）
3. 対象を絞るか。絞る場合はグループ（slab nominal depth）、対象（rock void）、ケース ID を空白区切りで入力（Enter で全て）。
   一部だけ判定し直すと、結果は前回の csv に上書きで合流する
4. A-scan の図を描くか（描かなければ判定と csv だけで速い）
5. 前回の解析と設定（T_w など）が違うときだけ、上書きするか。上書きしない場合は、別の解析名で実行し直す

**段階 2 で尋ねること**
1. 解析フォルダ（既定は `CAMPAIGN_DIR / analysis / ANALYSIS_NAME`）
2. |ρ| の閾値（既定は `RHO_MIN`。閾値ごとに別フォルダに出る）
3. フレネル帯の線（w = r_F, 2r_F, 4r_F）を描くか

出力形式（png、pdf）は `plot_polarity_maps.py` 先頭の `FORMATS` で決める。

## 判定の設定（原稿 2.5 節）

| 項目 | 値 |
|---|---|
| 背景の除去 | x(t) = 各ケース − ref_background |
| 送信波形 s(t) | ref_freespace（送信点から 1 m）の波形のうち、振幅が主ピークの 3% 以上の範囲（主ピークの −1.49 〜 +1.82 ns） |
| 主ピークの遅れ δt | 主ピークの時刻 − 1 m / c（約 2.68 ns。実行時に求めて表示する） |
| 到達時刻 τ | 表 2 の寸法による直下の往復時間（ケース JSON の `theory.nominal`）+ δt |
| 時間窓 | τ ± T_w、T_w = 1.5 ns |
| t′ の範囲 | \|t′ − τ\| ≤ 0.45 ns（送信波形の自己相関が最初に 0 になる時間差 0.47 ns より狭い） |
| 極性 | \|ρ\| が最大となる t′ での ρ の符号（ρ > 0 = 送信波形と同じ NPN） |
| Type 1 / 2 | 期待される極性と一致 / 逆 |
| Type 3 | 上面と底面のエコーが重なる（τ_bottom − τ_top が、送信波形の主ピークより前の長さと後の長さの大きい方 = 1.82 ns より小さい）、または \|ρ\| < 0.5 |

## 出力（`<キャンペーン>/analysis/ncc_v02/`）

```
ncc_v02/
├── polarity_results.csv       1 ケース・1 面につき 1 行（下の列の説明）
├── slab_check.csv             平行平板計算の判定（Type 1、|ρ| ≈ 1 になるはず）
├── analysis_settings.json     設定、δt、送信波形の切り出し範囲、自己相関のゼロ点（原稿に書く値の控え）
├── traces.npz                 背景を除いた全波形 x(t)（case_ids, x, dt）と送信波形
├── figs/transmitted_waveform.png   送信波形と切り出し範囲、自己相関と t′ の範囲
├── figs/transmitted_spectrum.png   送信波形（V/m）と振幅スペクトル（dB）。ピーク周波数
├── ascan/                     ケースごとの A-scan と判定（原稿の図 4 の元）
│   ├── rock/depth02m/H1.250m/rock_depth02m_H1.250m_W0.400m.png など   深さ > 高さ > 幅の違うケース
│   └── slab/rock/slab_rock_depth02m_H0.500m.png など
└── maps_rho0.50/              段階 2 の図（閾値ごとのフォルダ）
    ├── type_maps/type_map_rock_depth02m.png/.pdf など    まとめ図（横軸 幅、縦軸 高さ、色 Type、破線 w = r_F, 2r_F, 4r_F）
    ├── score_maps/score_map_rock_depth02m.png/.pdf など  補助図 (a)：ρ × 期待される符号（+1 期待どおり、−1 逆）
    ├── fresnel_normalized/fresnel_normalized_rock.png/.pdf など  補助図 (b)：横軸 w / 2r_F、深さを並べて比較
    └── type_counts.csv        パターン・面ごとの Type 1/2/3 の件数
```

### polarity_results.csv の主な列

| 列 | 内容 |
|---|---|
| `pattern` | rock/depth02m、void/depth04m、slab/rock など |
| `face` | top / bottom |
| `expected_polarity` / `observed_polarity` | 期待される極性 / 判定した極性 |
| `type`, `type_reason` | 1, 2, 3 と、Type 3 の理由（`overlap`, `low_corr`） |
| `rho_best`, `lag_best_ns` | \|ρ\| が最大のときの ρ と、そのときの t′ − τ |
| `rho_at_tau` | t′ = τ のときの ρ（ずらさない場合の値。参考） |
| `rho_pos_max`, `rho_neg_min` | t′ の範囲内での ρ の最大値と最小値 |
| `tau_ns`, `window_start_ns`, `window_end_ns` | 到達時刻と時間窓（δt を含む） |
| `tau_as_built_ns` | 格子上の実効寸法による到達時刻（参考） |
| `fresnel_radius_m`, `width_over_fresnel_diameter` | その面の r_F と w / 2r_F |
| `amplitude_ls`, `window_peak_abs` | 送信波形の倍率（最小二乗）と窓内の最大振幅 |

段階 2 は `type_reason` が `overlap` のものを Type 3 のまま残し、それ以外は指定した閾値で分類し直す。

### 上面と底面の重なり（ncc_v02 から）

* 到達時刻の差 τ_bottom − τ_top（csv の `separation_ns`）が、送信波形 s(t) の主ピークより前の長さ（1.49 ns）と
  後の長さ（1.82 ns）の大きい方より小さいとき、両面とも Type 3（`overlap`。csv の `pulses_overlap` = 1）。
  相手のエコーの主ピークが自分の送信波形の範囲に入る場合にあたる。判定に使った長さは
  analysis_settings.json の `method.overlap_separation_min_s` に記録する。
* 時間窓（τ ± T_w）が重なるだけなら判定する。csv の `windows_overlap` は記録として残す。
* ncc_v01 は時間窓の重なり（τ_bottom − τ_top < 2T_w = 3 ns）で Type 3 としていた。
  岩片 h = 0.125 m と空洞 h = 0.3 m（差は約 2.0 ns）は、ncc_v01 では Type 3、ncc_v02 では判定する。

### フレネル帯の線（type_maps、score_maps）

* 破線は w = r_F、2r_F、4r_F（フレネル帯の直径 2r_F の 0.5、1、2 倍）。深さ 1、2、4 m の全ての図に引く。
* 線の名前は凡例に載せず、線の左側に線の傾きに合わせて書く。名前の高さは線ごとに変えている
  （縦軸の範囲の 80%、62%、44%。`FRESNEL_LABEL_FRAC`）。その高さで線が図の外にあるときは、図の中にある部分の中央に書く。
* 底面の r_F は高さ h とともに大きくなるので、底面の線は右に傾く。上面の線は縦の直線。
* 段階 2 の「フレネル帯の線を描くか」で n と答えると、線を描かない。

### 一致度の図（score_maps）

* 一致度（agreement score）= ρ_best × σ。σ は期待される極性が送信波形と同じ（N-P-N）なら +1、逆（P-N-P）なら −1。
  |一致度| = |ρ_best| で、符号が Type 1（+）と Type 2（−）を分ける。
* カラーバーに閾値 ±（段階 2 で指定した閾値）の線を引き、左に数値（−1、−0.5、0.5、1）、右に区間の Type 名を書く
  （一致度 ≥ 0.5 が Type 1、≤ −0.5 が Type 2、その間 |一致度| < 0.5 が Type 3）。
* エコーが重なる Type 3 のマスは灰色（凡例 `Overlap (Type 3)`。該当がなければ凡例に出さない）。|ρ| が閾値未満のマスには黒い点。

### 送信波形のスペクトル

δt（主ピークの時刻 − 送受信点の距離 1 m / c。計算開始から主ピークが波源を出るまでの時間）は図に書かず、
analysis_settings.json の `transmitted_waveform.delta_t_s` とターミナルの表示で確認する。

`figs/transmitted_spectrum.png`（パネルのタイトルなし）
* 左：自由空間の波形（V/m）、切り出した s(t)、主ピーク。
* 右：計算時間全体の波形の振幅スペクトル（最大値を 0 dB）とピーク周波数。
  半値（振幅 0.5 倍 = −6 dB）の帯域は図に描かず、analysis_settings.json の `transmitted_waveform.spectrum` に記録する。

### A-scan 図

* 上段のタイトルは `A-scan: d 2 m, h 1.25 m, w 0.4 m`（表 2 の公称値。平行平板は w を省く）。
* 高さのフォルダ名とファイル名の寸法はメートル単位、小数 3 桁（`H0.125m`、`W0.400m`）。
  csv と traces.npz の `case_id` は元のまま（`rock_depth02m_H1250mm_W0400mm`）。
* 下段の拡大パネルの注記は、1 行目が一致度（`Agreement score = +0.95`。ρ_best × 期待される極性の符号で、
  plot_polarity_maps.py の一致度の図と同じ値）、2 行目が判定した極性と期待される極性。
  上面と底面のエコーが重なる Type 3 では、1 行目を `Overlap` とする。ρ_best と t′ − τ は polarity_results.csv にある。
* 下段の拡大パネル（上面、底面）の縦軸範囲は共通。黒いバーは t' を動かした範囲（τ ± 0.45 ns）、灰色の帯は時間窓（τ ± T_w）。
* 図とターミナルでは極性を `N-P-N`、`P-N-P` と書く。csv と JSON は `NPN`、`PNP` のまま。

### 図の凡例の文字（原稿との対応）

x、y は原稿で座標に使うので、図の凡例では波形を次の名前で書く。コードの変数名、この README の式、csv、JSON、npz は x(t)、y(t) のまま。

| コード | 図の凡例（原稿） | 図 |
|---|---|---|
| x(t) | s_obs(t) | A-scan 図（`analyze_polarity.py`）、当てはめの図（`echo_overlap_fit.py` の `cases/`） |
| y(t) | s_syn(t) | 合成波形の図（`echo_overlap_test.py` の `overlap_examples`、`overlap_custom`） |

## 計算モデルの図（plot_model_geometry.py）

各ケースの形状ファイル（.vti）から、媒質を固定の色で塗り分けたモデル図を描く（図 1 の素材）。

```bash
python plot_model_geometry.py
```

実行時に尋ねること（`[ ]` の中が既定値。Enter だけで既定値）
1. 対象：キャンペーンフォルダ（manifest.json の順に全ケース。既にある図は飛ばす）または .vti（そのケースだけ）。
   複数は `;` で区切る。既定は先頭の `CAMPAIGN_DIR`
2. 対象を絞るか（キャンペーンフォルダのとき）。グループ（reference slab nominal depth）、対象（rock void）、ケース ID
3. 拡大図に寸法線とフレネル帯の範囲を描くか
4. 図の上にケース名を描くか
5. 既にある図も作り直すか

出力形式（png、pdf）は先頭の `FORMATS` で決める。

出力は各ケースの .in と同じ階層の `geometry/` に、`<case_id>_model_full`（計算領域の全体）と
`<case_id>_model_zoom`（アンテナと反射体の周り）を PNG と PDF で保存する。

| 描くもの | 色・記号 | 読み取り元 |
|---|---|---|
| 真空・空洞（ε = 1） | white | .vti の Material |
| レゴリス（ε = 3） | light brown | 同上 |
| 岩片（ε = 6） | dark gray | 同上 |
| PML | blue（半透明、全体図のみ） | .vti の Sources_PML = 1 |
| 送受信点 | red の星（送受信点が別なら、送信点 = 星、受信点 = 下向き三角） | .vti の Sources_PML = 2、Receivers = 1 |

* 横軸はアンテナからの水平距離、縦軸は地表からの深さ（ケース JSON の地表の高さ）。縦横の縮尺は同じ。
* 反射体の輪郭線とグリッド線は描かない（媒質でない線は描かない）。補助目盛りは描く。
* 寸法線を描くと答えると、拡大図に寸法線（w, h, d, h_antenna）と
  上面・底面の第 1 フレネル帯の範囲（red の破線）を描いた `_annotated` 版を別に出力する。
* 1 ケース 2 図で約 4 秒（こちらの環境）。全 336 ケースで 20 分程度。

## 図の文字の大きさ（全ての図に共通の規則）

`figure_style.py` にまとめ、全ての作図スクリプトが最初に読み込む。個々の図では fontsize を指定しない。

| 対象 | 大きさ |
|---|---|
| タイトル、軸ラベル、カラーバーのラベル | 18 |
| 目盛り、凡例、図中の文字 | 14 |

文字が大きいので、タイトルと凡例には最低限の情報（線の意味や名称）だけを書く。

グリッド線（light gray の細い一点鎖線）と補助目盛りも `figure_style.py` で既定にしている。例外は次のとおり。

* モデル図：グリッド線なし（媒質でない線は描かない）。補助目盛りはあり。
* Type と一致度のマップ：補助目盛りなし（目盛りを計算の設定値に置いているため）。グリッド線はあり。
* 補助図 (b)：縦軸（高さと深さの組）の補助目盛りなし。

複数パネルの図にパネル番号（a、b など）は付けない（waveguide_phase.py から。既存の図は変えていない）。

## エコーの重なりの検証（4 章）: `echo_overlap_test.py`

底面のエコー R_B に、上面の角から出て底面で反射した成分 R_CL'、R_CR' が重なった合成波形を、
2.5 節と同じ方法（`polarity_core.ncc_face` と同じ式）で判定する。

    y(t) = s(t) + a·s(t − Δt)

* 時間軸 t は合成計算だけのもので、シミュレーションの時間軸（計算開始からの時刻）とは別。
  R_B の主ピークを t = 0 とする（s(t) は主ピークが t = 0 になるように切り出してある）。
* 第 1 項が R_B（振幅を 1 に規格化）。R_B の期待される極性は送信波形と同じ（N-P-N）とする。
  期待される極性が P-N-P の場合（空洞の底面）は、全体の符号を反転するだけで結論は同じ。
* 第 2 項が R_CL' + R_CR'。送受信点の間隔 0 m で反射体は左右対称なので、両者は同時に届く。
  まとめて振幅比 a の 1 つの波とする。a > 0 は R_B と同じ極性、a < 0 は逆の極性。Δt（≥ 0）は R_B に対する遅れ。
* 判定は実際の解析と同じ設定で、時間窓 [−T_w, T_w]、t′ の範囲 |t′| ≤ 0.45 ns、|ρ| < 0.5 は Type 3。
  T_w、t′ の範囲、閾値と送信波形は、解析フォルダの `analysis_settings.json` と `traces.npz` から読む。
* コードの内部では時間軸の途中に原点を置いて計算している（結果は同じ）。図の横軸は t（`t (ns)`）。

```bash
python echo_overlap_test.py     # 解析フォルダを尋ねる（Enter で CAMPAIGN_DIR / analysis / ANALYSIS_NAME）。数秒
```

ほかの設定はスクリプト冒頭の定数で決める：`DT_MAX_NS`、`DT_STEP_NS`（Δt の最大と刻み、ns）、`A_MAX`、`A_STEP`、
`EXAMPLE_DT_NS`、`EXAMPLE_A`（波形の例の Δt と a）、`CHECK_N`（無作為に選んだ組で `ncc_face` / `classify` を直接呼んで照合する数）、
`FORMATS`、`OUT_DIR`（出力フォルダ。None なら `<解析フォルダ>/overlap_test`）。

**t′ の範囲を変えた結果（自動で追加）**

* 1 回の実行で、既定の結果（`overlap_test/`、t′ の範囲は analysis_settings.json の値）に加えて、
  t′ を動かす範囲だけを変えた結果を、スクリプト冒頭の `LAG_MAX_EXTRA_NS`（既定 `[0.2, 0.8]` ns）の値ごとに作る。
  時間窓 T_w と閾値は変えない。出力は同じ階層の `overlap_test_lag0.20/`、`overlap_test_lag0.80/`（中身は同じ種類のファイル）。
  `OUT_DIR` を指定したときは、そのフォルダ名に `_lag{値}` を付けたフォルダを同じ階層に作る。
* 既定と同じ値は作らない。`LAG_MAX_EXTRA_NS = []` にすると既定の結果だけを作る。
* 極性マップの等高線の値は、`MAP_LABEL_POS` が既定の設定に合わせてあるので、t′ の範囲を変えた結果では自動で置く。
* 送信波形の自己相関が最初に 0 になる時間（0.47 ns）より広い値では、ずれた位置の山で逆符号に合う判定が起きうる（ターミナルに注意を出す）。
* overlap_settings.json の `lag_max_overridden` と `lag_max_s_in_analysis_settings` に、変えたことと元の値を記録する。

出力（`<解析フォルダ>/overlap_test/`）

| ファイル | 内容 |
|---|---|
| `overlap_map.png/.pdf` | 横軸 Δt、縦軸 a、色 一致度。等高線は −0.9、−0.5、0、0.5、0.9（`MAP_LEVELS`。正と 0 は実線、負は点線。太さは全て `MAP_LW`）で、線を中断して値を書く（位置は `MAP_LABEL_POS`。範囲や閾値を変えたら見直す）。一致度が隣の格子点との間で跳ぶ所（差 > `JUMP_MIN` = 0.2）は、その値が実際には現れないので線を引かない（色の境目だけになる）。a = 0 に白の点線（上が R_B と同じ極性、下が逆の極性） |
| `overlap_examples.png/.pdf` | 合成波形の例（行 a、列 Δt）。A-scan 図の拡大パネルと同じ描き方：黒の実線が y(t)、blue の破線が第 1 項 s(t)（R_B）、green の点線が第 2 項 a·s(t − Δt)（R_C）、赤の実線が最も合った位置 t′ に置いた s(t − t′)、灰色の帯が時間窓 [−T_w, T_w]、下端の黒いバーが t′ の範囲、黒の破線が t = 0。右下に一致度（`Agreement score`）と Type を書く |
| `overlap_results.csv` | Δt、a ごとの ρ、最も合った t′（`lag_best_ns`）、t′ = 0 での ρ（`rho_at_tau`）、一致度、極性、Type |
| `overlap_threshold.csv` | Δt ごとに、Type 2 になる最小の \|a\|（同じ極性 / 逆の極性） |
| `overlap_settings.json` | 設定、ncc_face との照合結果、要約 |
| `custom/overlap_custom_a{a}.png/.pdf` | 指定した a と Δt の合成波形。a ごとに 1 枚で、1 行に Δt の数だけパネルを並べる（高さは固定、横幅はパネルの数に比例）。描き方と中身は `overlap_examples` と同じ。ファイル名の a は小数点を p にする（例 a = −1.5 は `overlap_custom_a-1p50`） |
| `custom/overlap_custom.csv` | 指定した a、Δt ごとの ρ、最も合った t′、t′ = 0 での ρ、一致度、極性、Type |

**指定した a と Δt の合成波形（`overlap_custom.json`）**

* スクリプトと同じフォルダの `overlap_custom.json` に、a ごとのグループを書く。1 つの a に指定する Δt の数は自由。
  ファイルが無ければ、注意を表示してこの出力だけを飛ばす（実行時の質問は増えない）。

```json
{
  "groups": [
    {"a": -1.5, "delta_t_ns": [0.2, 0.45, 0.52]},
    {"a": 1.8, "delta_t_ns": [1.2, 1.25, 1.3, 1.35]},
    {"a": -1.0, "delta_t_ns": [1.0]}
  ]
}
```

* 図と csv は出力フォルダの中のサブフォルダ `custom/`（`CUSTOM_SUBDIR`）にまとめる。既定の結果と、t′ の範囲を変えた各フォルダ（`overlap_test_lag0.20/` など）の両方に出す。
* 縦軸の上端は 1 + |a|（最低 1.2）、下端はその −1.5 倍（`YMIN_FACTOR`。右下の文字が波形に重ならないように下を広げる。`overlap_examples` も同じ）。横軸の右端はそのグループの最大の Δt に合わせる。図の高さは `CUSTOM_FIG_H`（3.4 in）。
* Δt はマップの範囲（`DT_MAX_NS`）を超えてもよい（合成計算の範囲を広げる）。同じ a を 2 回書くと、後の図で上書きされる。
* パネルを描く部分は `overlap_examples` と共通の関数（`draw_example`）にした。`overlap_examples` の図と csv は前の版と同じ。

## 底面エコーと角エコーの遅れ時間差（考察 4.1 節）: `corner_delay_map.py`

上面の角から出て底面で反射した角エコー R_C'（R_CL' と R_CR' をまとめる）の、底面エコー R_B に対する遅れ Δt を、
等価距離による近似で見積もる（Notion「底面エコーと角エコーの遅れ時間差の見積もり」）。段階 1 の
polarity_results.csv と analysis_settings.json（アンテナの高さと誘電率）だけを読む。

```bash
python corner_delay_map.py     # 解析フォルダを尋ねる（Enter で CAMPAIGN_DIR / analysis / ANALYSIS_NAME）。数秒
```

* D_top = h_antenna + d / √ε_regolith、D_ret = D_top + 2h / √ε_target として、
  Δt = [√(D_top² + (w/2)²) − D_top + √(D_ret² + (w/2)²) − D_ret] / c（入射側 + 戻り側）。
* 空洞の R_C' は R_B と逆の極性なので、|a| ≥ 1 を仮定し、Δt ≤ `DT_C_NS`（0.54 ns。合成波形テストで逆極性・|a| ≥ 1 のとき
  Type 2 になる Δt の上限、t′ の範囲 0.45 ns）なら Type 2 と予想する。岩塊は予想せず、Δt のマップだけを描く。
* 一致数の分母は Type 3 を含むケースの総数とする。Type 3 は予想できないので一致に数えない（Type 1 と 2 だけの件数も summary に `n_type12` として残す）。

出力（`<解析フォルダ>/corner_delay/`）

| ファイル | 内容 |
|---|---|
| `void_delay_map.png/.pdf` | 空洞の底面、深さ 1、2、4 m（`DEPTHS_M`）。Δt の等高線（dark gray、0.25、0.5、1、2、3 ns = `DELAY_LEVELS_NS`。値は高さ `LABEL_Y_M` で線の上に書く）、予想が Type 2 になる範囲（blue の網掛け、境界 Δt = `DT_C_NS` は黒の太線）、シミュレーションの Type（点）、予想と合わないケース（白抜き。枠は Type の色）。凡例は図の右の外 |
| `rock_delay_map.png/.pdf` | 岩塊の底面。Δt の等高線とシミュレーションの Type（点）。予想の網掛けはなし |
| `corner_delay.csv` | ケースごとの深さ、幅、高さ、Δt_inc、Δt_ret、Δt、予想した Type（空洞のみ）、シミュレーションの Type |
| `corner_delay_summary.json` | 設定と、空洞の深さごとの一致数（`n_agree` / `n_total`）、Type 2 の一致数、Type 3 の件数 |

ncc_v02 では、空洞の底面の予想は深さ 1 m で 18/22（Type 2 は 1/2）、2 m で 99/121（12/16）、4 m で 18/22（2/2）一致（うち Type 3 は 3、15、3 件）。

## 底面エコーへの二つの波の当てはめ（考察 4.1 節）: `echo_overlap_fit.py`

合成波形テストと同じ形の式を、シミュレーションの空洞の底面エコー x(t)（traces.npz）に当てはめ、
底面エコー R_B に対する角エコー R_C の遅れ Δt と振幅比 a を読み取る。時間差モデル（`corner_delay_map.py`）の Δt と比べるため。

```bash
python echo_overlap_fit.py     # 解析フォルダを尋ねる。全 165 ケースで約 4 分（図込み）
```

* 時間窓 τ ± T_w で x(t) ≈ A·s(t − t₁) + B·s(t − t₂) とし、A と B は最小二乗、t₁ と t₂ は格子の総当たり。
  t₁ − τ は ±0.45 ns（`T1_RANGE_NS`。t′ の範囲と同じ）、Δt = t₂ − t₁ は 0.05〜2 ns（`DT_MIN_NS`、`DT_MAX_NS`。R_C は R_B より必ず遅れる）、
  刻み 0.01 ns（`STEP_NS`）。a = B / A。
* 空洞の R_B は P-N-P なので、A < 0 の組だけから選ぶ。R_C の極性（a の符号）は自由。
* 残差 = √(1 − 説明できたエネルギー / x の窓内のエネルギー)。
* 信頼できる当てはめ：残差 ≤ 0.20（`RESID_MAX`。説明できないエネルギー 4% 以下。ncc_v02 の残差の分布の切れ目 0.17〜0.26 の間）、
  a < 0（R_C が R_B と逆極性）、Δt が範囲の端に張り付いていない。
* モデルの Δt と予想した Type は `corner_delay_map.py` の式と境界（`DT_C_NS`）で計算する。
  当てはめた (a, Δt) の合成波形を 2.5 節の方法で判定した Type も記録する（R_B の極性は期待どおりとした場合）。
* 残差マップで、谷が斜め（t₁ + Δt ≈ 一定）に伸びるケースは、片方の波が支配的で Δt が決まりにくい。

出力（`<解析フォルダ>/overlap_fit/`）

| ファイル | 内容 |
|---|---|
| `overlap_fit.csv` | ケースごとの t₁ − τ、当てはめた Δt、A、B、a、残差、信頼できるか、端に張り付いたか、モデルの Δt（入射側、戻り側、合計）、予想した Type、シミュレーションの Type、合成波形の Type |
| `overlap_fit_summary.json` | 設定と、深さごとの件数、信頼できるケースの「当てはめ / モデル」の Δt の比の中央値 |
| `fit_vs_model_delay.png/.pdf` | 横軸 モデルの Δt、縦軸 当てはめた Δt（信頼できるケース、深さで色分け、1:1 の黒の破線）。軸は 2.5 ns まで（`COMPARE_MAX_NS`。それより大きいモデルの Δt は描かない） |
| `fit_vs_model_delay_by_width.png/.pdf` | 同じ点を、深さをマーカーの種類（○ 1 m、□ 2 m、△ 4 m。`DEPTH_MARKER`）、幅を色（matplotlib の既定の色を幅の小さい順に）、高さを色の濃さ（最も低い 0.3 m で幅の色を 30% だけ残し、最も高い 6 m で元の色。`SHADE_MIN`。縁は元の色）で分けた図。凡例は図の右の外、その下に濃さの向きを示す灰色のバー（両端に h = 0.3 m、h = 6 m）。同じ色・同じマーカーの点が、高さだけが違うケースの組になる |
| `cases/<ケース>.png/.pdf` | Type 1、2 で予想と合わなかったケース（代表例）。左：時間窓の底面エコー（黒）、当てはめの合計（red）、第 1 項（blue の破線、R_B）、第 2 項（green の点線、R_C）、時間窓（灰色の帯）。右：残差の総当たりマップ（横軸 t₁ − τ、縦軸 Δt、viridis。各点の a は最小二乗の最良値で、タイトルは `Residual (best a)`）。最小の点に white の星、モデルの Δt に dark gray の破線。R_B が N-P-N（A ≥ 0）になる格子点は描かない（白） |
| `cases/others/<深さ>/<高さ>/<ケース>.png/.pdf` | それ以外のケース（予想と合ったもの、Type 3）。描き方は同じ |

ncc_v02（v1.2.0）では、信頼できる当てはめは深さ 1 m で 5/22、2 m で 40/121、4 m で 9/22 件。まとめの図に描くのは 37 件
（モデルの Δt が 2.5 ns 以下）で、v1.1.0 と同じ点・同じ値。信頼できるケースの「当てはめ / モデル」の Δt の比の中央値は
深さ 1 m で 0.55、2 m で 0.55、4 m で 0.88（当てはめた Δt はモデルより短く、浅いほど短い）。
深さ 2 m・高さ 0.3 m・幅 3 m 以上の 6 件は a ≈ −0.1（R_C がほぼない）で信頼できる条件を満たすが、Δt に意味はない（図には描かない）。

## エコーの位相と導波路モデル（考察）: `waveguide_phase.py`

幅の狭い岩塊が誘電体の平板導波路として働き、底面エコーの位相を高さに比例して進める、という説明を A-scan で確かめる。
段階 1 の出力（traces.npz、polarity_results.csv、analysis_settings.json）だけを読む。

```bash
python waveguide_phase.py     # 解析フォルダを尋ねる（Enter で CAMPAIGN_DIR / analysis / ANALYSIS_NAME）。数十秒
```

* **位相回転テスト**：送信波形の位相を一様に φ 回した波形（s(t)cos φ − H[s](t)sin φ、H はヒルベルト変換）を
  2.5 節の方法で判定する。φ が 90° を超えると Type 2 になる（ncc_v02 では 90° で ρ が +0.87 から −0.87 に跳ぶ）。
* **エコーの位相 φ**：時間窓 τ ± T_w で、エコーと送信波形の解析信号の相関をとる。相関の絶対値が最大になる t′
  （|t′ − τ| ≤ `SEARCH_NS` = 1 ns）で包絡線を合わせ、そこでの偏角を φ とする（期待される極性 = 0°）。t′ − τ を包絡線の遅れとする。
  上面と底面のエコーが重なるケースは計算しない。
* **導波路モデル**（岩塊の底面）：誘電体の平板（幅 w、比誘電率 ε_t、周囲 ε_b）の基本モードの伝搬定数 β から、
  位相の進み 2h(k_t − β) と群遅延を求める。周波数はスペクトルのピーク、誘電率は analysis_settings.json の値。
  空洞は周囲より誘電率が低く導波路にならないので、モデルの値は空欄。
* **フレネル帯の位相**（全ての面）：幅 w の帯状の反射面（2D）の、無限平面に対する反射の位相（フレネル積分）。
  予想 = フレネル帯の位相 + 導波路の位相 が 90〜270°（+360° の倍数）なら Type 2 と予想する（岩塊の底面と上面）。
* **位相と高さの関係**：深さ `DEPTH_M`（2 m）の対象・面・幅ごとに、高さ方向に折り返しを戻した φ を直線で当てはめた傾きと標準誤差。
  直線からのずれには高さに対する曲がりのような系統的なものも含まれるので、標準誤差は不確かさを小さめに表すことがある（ずれの RMS も csv に出す）。

出力（`<解析フォルダ>/waveguide_phase/`）

| ファイル | 内容 |
|---|---|
| `phase_estimates.csv` | ケース・面ごとの φ、包絡線の遅れ、フレネル帯の位相、導波路の位相と群遅延、予想した Type（空洞・上面も参考として出す） |
| `phase_slope.csv` | 深さ 2 m の、対象・面・幅ごとの位相の傾き（観測、その標準誤差、直線からのずれの RMS、モデル。モデルは岩塊の底面だけ） |
| `phase_summary.json` | 設定、位相回転テストの境界、予想した Type の一致数、傾きの相関 |
| `phase_rotation_test.png/.pdf` | 左：位相を回した送信波形、右：判定した ρ と φ |
| `rock_bottom_phase.png/.pdf` | 岩塊の底面：高さに対する φ（幅 0.2、0.4、0.8、1.2 m）と予想。blue の帯が Type 2 になる位相 |
| `void_bottom_phase.png/.pdf` | 空洞の底面（参考）：高さに対する φ（幅 0.6、1.2、1.8、2.4 m）。黒線はフレネル帯の位相だけ |
| `top_phase_fresnel.png/.pdf` | 上面（参考）：w / 2r_F に対する φ とフレネル帯の位相 |
| `phase_slope.png/.pdf` | 岩塊の底面：幅に対する傾き（縦軸 dφ/dh、°/m）。エラーバーは直線の当てはめの標準誤差。左：幅 1.2 m 以下（`NARROW_MAX_W_M`）、右：全ての幅 |
| `type_map_predicted.png/.pdf` | 岩塊の底面：深さ 1、2、4 m（`TYPE_MAP_DEPTHS_M`）の Type（点の色）と、予想が Type 2 になる範囲（blue の網掛け、境界は黒線）。境界は予想の位相 90° から 180° ごとで、図の上に 90° と 270° の値を書く（`PHASE_LABELS_DEG`）。予想と合わないケースは白抜き（枠は Type の色）。凡例は図の右の外 |

ncc_v02 では、岩塊の底面の予想した Type は 164 件中 160 件（Type 2 は 20 件中 18 件。深さ 1 m と 4 m は 22 件全て、2 m は 120 件中 116 件）一致。
傾きは幅 0.2 m で観測 258 ± 5 °/m、モデル 230 °/m、幅 0.4〜0.8 m で観測がモデルの 1.5〜1.7 倍。
幅 1.6 m 以上は角からの成分が混ざり、傾きがばらつく。

## 予想マップと観測された空洞・岩塊のサイズの比較（考察 4.3 節）: `size_comparison_map.py`

底面エコーが Type 2 になると予想される範囲に、文献の幅（直径）と高さを重ねる。深さは 1、2、4 m（`DEPTHS_M`）を仮定する。
予想は `corner_delay_map.py`（空洞）と `waveguide_phase.py`（岩塊）の関数を使い、解析フォルダからは analysis_settings.json だけを読む。

```bash
python size_comparison_map.py     # 解析フォルダを尋ねる（Enter で CAMPAIGN_DIR / analysis / ANALYSIS_NAME）。1〜2 分
```

* 文献値は冒頭の `POINTS`（点と最小・最大のバー）、`RATIO_LINES`（高さ/幅の比の直線）、`HEIGHT_LINES`（高さ一定の直線）に、出典のコメントとともに書く。
  図から読み取った値は、Thomas+2025 の直径の最小と最大（同文献の Fig. 2B）だけ。直径の平均は、本文の回帰式と高さの平均から求めた。
* 周波数は 500 MHz（ノミナル）、800 MHz、1250 MHz（`FREQS_MHZ`）。500 MHz 以外は、送信波形を時間方向に 500 / f 倍に縮めた形と仮定した参考値で、
  波長と `DT_C_NS` を 500 / f 倍、スペクトルのピーク周波数を f / 500 倍にする。
* 岩塊の白抜きの点と、比の直線と同じ色の破線は、幅と高さを入れ替えた（縦向きの）場合。light gray の範囲は、導波路の位相の進みが 4 周期（`N_CYCLE_MAX`）を超え、
  Type 1 と 2 が細かく入れ替わる範囲。
* 岩塊の図の黒線は予想の位相 90° から 180° ごと。90°、270°、450° の線に値を書く（`PHASE_LABELS_DEG`、位置は `PHASE_LABEL_W_M`）。
* 破線の枠はシミュレーションで計算した範囲（500 MHz の図だけ）。枠の外は予想の式の外挿。
* 上面と底面のエコーの重なり（Type 3）は図に示していない。

出力（`<解析フォルダ>/size_comparison/`）

| ファイル | 内容 |
|---|---|
| `void_size_0500MHz.png/.pdf` など | 空洞（周波数ごとに 1 枚、深さ 3 種類） |
| `rock_size_0500MHz.png/.pdf` など | 岩塊（同上） |
| `size_comparison.csv` | 文献の点（平均または代表値）ごとの、予想した Type |

## 下向きに進む波の横方向の分布（考察）: `waveguide_profile.py`

幅の狭い岩塊が導波路なら、岩塊の中を下向きに進む波の横方向の分布は、中で cos 型、側面の外で指数関数的に減る形になる。
gprMax の #snapshot の出力から分布を求め、平板導波路の基本モードと比べる。1 回の実行で 1 ケース。

```bash
python waveguide_profile.py
```

実行時に尋ねること（`[ ]` の中が既定値。Enter だけで既定値）
1. geometry.vti のパス（対象ケースの `<case_id>_geometry.vti`）
2. スナップショットの時間間隔（既定 0.5 ns。snapshot<n>.vti の時刻を n × 間隔とする。k_plot_snapshot.py と同じ）
3. アンテナの x と地表の y（ケース JSON から求めた値を表示する）

スナップショットは geometry.vti と同じフォルダの `*_snaps` から読む（1 つでなければ尋ねる）。vtk は使わない。

* 反射体（ケース JSON の materials.target.gprmax_name）の側面と上面・底面を geometry.vti から求める。
* 上面からの深さが高さの 25、50、75%（`DEPTH_FRACTIONS`）の 3 つの深さで、側面の外側 0.5 m（`MARGIN_M`）までの Ez の時系列を作り、
  10 倍に補間（`UPSAMPLE`）してヒルベルト変換で包絡線を求める。
* 下向きの波がその深さに届く時刻 t_d の前後 1.5 ns（`GATE_NS`）の間で包絡線の最大値をとり、中央の値で規格化する。
  t_d = δt + (h_antenna + d_top √ε_b + (z − d_top) √ε_t) / c、δt = 2.68 ns（`DELTA_T_NS`）。
* 横のレゴリスを通る波の到達時刻が時間帯に入る深さでは、ターミナルと profile_summary.json（`regolith_wave_in_gate`）に注意を出す。
  高さ 1.25 m の岩塊では、25% と 50% の深さで時間帯に入る（t_d との差 0.75、1.49 ns）。
* モデル：周波数 490 MHz（`FREQ_HZ`）の平板導波路の基本モード（中 cos(k_x x)、外 cos(k_x w/2) exp(−γ(|x| − w/2))）。
  側面の外（側面から 3/γ まで）の包絡線の対数を直線で当てはめ、1/e になる距離を左右で求めて 1/γ と比べる
  （幅 0.4 m の岩塊で 1/γ = 6.0 cm）。誘電率が周囲より低い（空洞）場合はモデルを描かない。
* 誘電率はケース JSON から読む（無ければ冒頭の定数 3 と 6）。

出力（`<geometry.vti のフォルダ>/waveguide_profile/`）

| ファイル | 内容 |
|---|---|
| `profile.png/.pdf` | 深さごとの列。上段：t_d に一番近いスナップショット（Ez を各パネルの最大値で規格化、blue-white-red。黒の細線が反射体の輪郭、黒の破線が分布をとった深さ。縦は反射体の上面の 0.3 m 上から底面の 0.3 m 下まで（`SNAP_MARGIN_Y_M`）、グリッド線なし）。下段：横方向の分布（黒の実線がシミュレーション、red の破線が基本モード、dark gray の帯が反射体）。上下の横軸は反射体の中心からの水平距離で共通 |
| `profile_75.png/.pdf` | 深さ 75%（`SINGLE_FRACTION`）だけの図（原稿用）。左がスナップショット、右が横方向の分布。描き方は `profile` と同じ。図全体の大きさは全てのケースで 18.9 × 5.7 in（`SINGLE_FIG_IN`）なので、同じ倍率で貼れば大きさがそろう。スナップショットの高さは 4.2 in（`SINGLE_H_IN`）で、幅は縦横の縮尺が同じになるように決める（最大 7.8 in = `SINGLE_SNAP_W_MAX_IN`。超えるときは横に縮め、ターミナルに注意を出す）。幅の余りは左の余白にする。分布のパネルは 4.5 × 4.2 in（幅は `SINGLE_PROFILE_W_IN`）で、位置も共通。凡例は右の外 |
| `profiles.csv` | 深さ、反射体の中心とアンテナからの水平距離、規格化した包絡線の最大値、モデルの値 |
| `profile_summary.json` | 寸法、誘電率、周波数、深さごとの時間帯とレゴリスを通る波の到達時刻、当てはめた減衰の距離とモデルの 1/γ |

確認：基本モードの形をそのまま与えた合成のスナップショットで、減衰の距離 6.0 cm を再現した。

分布は深さごとに時間帯の中の最大値をとるので、上段のスナップショットは「その深さに下向きの波が届く時刻 t_d に一番近い 1 枚」で、分布そのものとは時刻が少し違う。使ったファイルと時刻は profile_summary.json の `snapshot_for_figure` に記録する。