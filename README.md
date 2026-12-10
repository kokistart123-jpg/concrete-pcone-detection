# Concrete Form-Tie (P-Cone) Detection — Scratch & Domain-Only Vision Pipeline

コンクリート壁面画像（SDNET2018 Wall サブセット）から、施工時の型枠セパレーター跡（**Pコン跡**）を高精度に自動検出する画像分類パイプラインです。  
**「外部データ・ImageNet 等の事前学習済み重み完全禁止（`pretrained=False`）」「正例率 1.92%（194 / 10,079 枚）の極端なクラス不均衡」「84% がタイル境界で切れている」**という実務に近い厳しい制約下で、データ構造の発見・異種パラダイム設計・エラー分析駆動の改善サイクル・物理制約後処理を組み合わせ、**5-fold 写真ID単位のリークなし Nested OOF CV で F1 = `0.9457`・PR-AUC = `0.9772`・ROC-AUC = `0.9985`** を達成しました。

![Iterative 5-Fold CV Progression](docs/cv_progression.png)

---

## 1. 課題設定と 3 つの技術的ハードル

1. **事前学習モデル・外部データの禁止**：ImageNet 等の事前学習重み（`pretrained=True`）や外部 API を一切使用せず、SDNET2018 のみから特徴表現を獲得する必要がある。
2. **極端なクラス不均衡（1.92%）**：学習 10,079 枚（40 枚の高解像度壁面写真）のうち正例はわずか 194 枚。さらに同一撮影写真由来のタイル間リークを防ぐため、**写真ID単位の 5-fold `StratifiedGroupKFold`** による厳密評価が必須。
3. **正例の 84.0% がタイル境界で分断**：単体 256×256 タイルだけを見ると、隅の数ピクセルしか写らず判別不能な正例が多数存在する。

---

## 2. システム全体構成とアプローチ

```mermaid
flowchart LR
    A["256x256 Wall Tiles"] --> B["14x18 Grid Reconstruction<br/>(stitch_cache.py)"]
    B --> C1["Paradigm A: Full-Wall Dense FPN<br/>P2/P3 High-Res MIL Pooling<br/>(ResNet18 / ConvNeXt-Nano)"]
    B --> C2["Paradigm B: 6ch Tile-Stitched CNN<br/>CenterTileMask + RoI Pooling<br/>(ResNet34d / ConvNeXt-Nano)"]
    B --> C3["Orthogonal Baseline<br/>Classical CV (MorphOpen/DoG/Div)<br/>+ LightGBM / ExtraTrees"]
    D["SDNET2018 D+P Only (37,954 imgs)<br/>Multi-Task + Synthetic Cone Pretrain"] --> C1
    D --> C2
    C1 --> E["Threshold-Aligned Logit Ensemble<br/>+ 4-Connected Giant-Pipe Filter<br/>+ 4-Neighbor Boundary Rescue"]
    C2 --> E
    E --> F["Verified Predictions<br/>Nested OOF F1 = 0.9457"]
```

### 核心となった 4 つの工夫

#### ① 境界ピクセル連続性による「14×18 元壁面写真」の再結合（[stitch_cache.py](src/stitch_cache.py)）
- 隣接タイル間の境界ピクセル L1 差分を検証し、全写真が「14 行 × 18 列（行優先、右へ `+1`・下へ `+18`）」の元壁面写真（`3584×4608`）を分割したものであることを特定（[eda_stitch.py](src/eda_stitch.py)）。
- 連結成分分析により、正例 194 枚のうち **163 枚（84.0%）が 2 タイルまたは 2×2 の 4 タイルにまたがるクラスタ**であることを発見。ステッチ再結合により、端切れ Pコン跡を完全な円として認識可能にしました。
- 外周端の反射パディングは偽の鏡像 Pコン跡を生成するため、写真平均色パディング＋**有効領域マスクチャネル（`ValidMask`）**を採用しました。

#### ② 異種 2 パラダイムのアーキテクチャ設計（全て `pretrained=False`）
- **パラダイム A：Full-Wall Dense FPN + 高解像度 MIL 検出器**（[train_fullwall_fcn.py](src/train_fullwall_fcn.py)）
  - 5×5 タイル領域に `RGB + 写真相対輝度 (RelGray) + ValidMask` の 5ch を入力。
  - 小面積の Pコン跡が Global Average Pooling で希釈される問題を解決するため、高解像度特徴（stride 4 `P2`・stride 8 `P3`）上でタイル単位の **Max + LogSumExp（Multiple Instance Learning）プーリング**を行い、壁面全体の確率マップを一括出力（マルチスケール＋16× TTA）。
- **パラダイム B：高解像度 6ch ステッチタイル分類器＋マスク誘導 RoI プーリング**（[train_tile_stitched.py](src/train_tile_stitched.py)）
  - 対象タイル周囲に ±128px の文脈を付与した 512×512 画像に、対象タイル領域を厳密に示す **`CenterTileMask` チャネル**を追加（計 6ch）。
  - RGB 画像とマスクを同時に連続アフィン変換（回転・拡大縮小・平行移動・**斜め撮影の扁平楕円を再現する非等方アスペクト比伸縮**）することで、**境界ラベルを 100% 厳密に保存したまま**データ拡張を実現。
  - `CenterTileMask` 内限定の **Mask-Guided RoI Max/Avg Pooling** と周辺コンテキストを統合し、「境界の数 px 内側か外側か」を精密判定しました。

#### ③ SDNET2018 別部位（`D+P` のみ）を用いたドメイン内合法事前学習（[pretrain_sdnet.py](src/pretrain_sdnet.py)）
- 評価対象 `W`（Wall）とは完全に独立した `D`（Deck）＋ `P`（Pavement）37,954 枚のみを使用。
- 既存ラベルの 4 クラス分類（`CD/UD/CP/UP`）＋4 方向回転予測に加え、純粋な数式処理でコンクリート表面上に陰影付きの円形・楕円形くぼみを合成した **疑似 Pコン跡検出タスク** を同時学習。外部データゼロのままコンクリート特有のテクスチャと円形陰影表現を獲得しました（単体 `tile_stitched_r34d_sdnet` で PR-AUC `0.9524`）。

#### ④ OOF エラー全件目視に基づく改善サイクル＆物理制約後処理（[error_analysis.py](src/error_analysis.py), [final_ensemble.py](src/final_ensemble.py)）
- 各モデルの OOF 誤検知（FP）・見逃し（FN）を全件可視化して原因を特定し、1 対 1 で対策を投入しました。
  - **誤検知（壁面の黒色金属配管・豆板欠け）** → 学習 Fold 内の暗部負例を教師なしで重点抽出する **暗部異常ハードネガティブマイニング** を導入。
  - **見逃し（斜め撮影の扁平・ボケ・低コントラスト Pコン跡）** → **非等方アスペクト比伸縮**＋**ボケ Augmentation（3×3 / 5×5）** を導入。
  - **物理幾何フィルタ**：本物の Pコン跡は最大でも `2×2` タイルに収まる一方、壁面配管などの巨大構造物は 7 タイル以上（3×3 以上）の 4 連結塊を形成する物理特性を利用し、巨大連結塊のみを抑制（適用順序のバグ修正も含め Nested OOF F1 を大きく改善）。

---

## 3. 実験結果の推移（5-Fold 写真ID単位 StratifiedGroupKFold）

すべての比較・閾値設定・後処理の採否は、4 Fold で閾値を決定し残り 1 Fold で評価する **不偏 Nested OOF F1** で厳密に検証しました。

| モデル / 実験ステップ | 手法・特徴（すべて `pretrained=False`） | OOF PR-AUC (AP) | OOF ROC-AUC | Global Best F1 | **Unbiased Nested F1** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Classical CV v2 | 耐ひび割れモルフォロジー開処理 + DoG + 勾配発散 + 壁面格子 (LightGBM) | 0.9223 | 0.9962 | 0.8841 | 0.8616 |
| Classical CV v3 | ＋極小スケール＋CLAHE＋金属配管除外＋内外境界比 (LightGBM / ExtraTrees) | 0.9332 | 0.9925 | 0.8960 | 0.8763 |
| Model 1 (`fullwall_r18_scratch`) | Full-Wall Dense FPN (`P2+P3+P4` MIL) / `resnet18` 完全スクラッチ・16× TTA | 0.9030 | 0.9930 | 0.9100 | 0.8906 |
| Model 2 (`fullwall_convnext_nano_sdnet`) | Full-Wall Dense FPN / `convnext_nano`・SDNET `D+P` 事前学習・暗部HN・非等方伸縮 | 0.9109 | 0.9912 | 0.8969 | 0.8782 |
| Model 3 (`tile_stitched_r34d_sdnet`) | 高解像度 6ch ステッチ分類 (Mask-Guided RoI Pooling) / `resnet34d`・SDNET `D+P` | 0.9524 | 0.9982 | 0.9195 | 0.9010 |
| Model 4 (`tile_stitched_convnext_nano_sdnet`) | 高解像度 6ch ステッチ分類 / `convnext_nano`・SDNET `D+P` | 0.9073 | 0.9969 | 0.8976 | 0.8906 |
| **Final Ensemble** | **閾値整合ロジット統合**（`TS-R34d 0.60 + FW-R18 0.20 + FW-ConvNeXt 0.20`）＋ **巨大配管フィルタ** ＋ **4近傍端切れ救済** | **0.9772** | **0.9985** | **0.9485** (FP=10, FN=10) | **0.9457** (TP=183, FP=10, FN=11) |

- **Fold 別 F1（単一閾値 `0.4750`）**：Fold 0 `0.9846` / Fold 1 `0.9474` / Fold 2 `0.9873` / Fold 3 `0.8718` / Fold 4 `0.9438`

---

## 4. ディレクトリ構成

```text
concrete-pcone-detection/
├── README.md
├── requirements.txt
├── docs/
│   └── cv_progression.png          # 5-fold CV 改善推移グラフ
└── src/
    ├── config.py                   # パス設定（環境変数対応）・ファイル名パーサー
    ├── utils.py                    # 写真ID単位 5-fold CV・Nested F1 評価・提出検証
    ├── eda_stitch.py               # 境界ピクセル連続性検証・学習データ可視化
    ├── stitch_cache.py             # 14x18 元壁面写真のステッチ再結合キャッシュ生成
    ├── pretrain_sdnet.py           # SDNET2018 D+P のみによる合法マルチタスク事前学習
    ├── train_fullwall_fcn.py       # パラダイムA: Full-Wall Dense FPN + MIL 検出器
    ├── train_tile_stitched.py      # パラダイムB: 6ch ステッチタイル分類器 (RoI Pooling)
    ├── fe_classical_lgb.py         # 古典CV特徴量ベースライン (v1)
    ├── train_classical_lgb_v2.py   # 古典CV校正・壁面格子特徴量モデル (v2)
    ├── fe_classical_v3.py          # エラー分析反映版 古典CV特徴量 + LightGBM (v3)
    ├── error_analysis.py           # OOF FP/FN 全件ステッチ可視化ツール
    ├── final_ensemble.py           # 閾値整合ロジット統合・物理後処理・Nested CV 検証
    └── optimize_final_weights.py   # 最終アンサンブル重み検証・出力スクリプト
```

---

## 5. セットアップ・実行方法

> **注記**：本リポジトリにはコードのみを含みます。画像データセット（SDNET2018）およびラベルファイルは含まれていません。

1. **環境構築**（Python 3.12 / CUDA 対応 GPU 推奨）
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
   pip install -r requirements.txt
   ```
2. **データ配置**
   - [SDNET2018](https://digitalcommons.usu.edu/all_datasets/48/) を取得・展開し、`data/SDNET2018/`（または環境変数 `PCONE_SDNET_DIR`）に配置。
   - ラベルファイル（`train_label.csv`, `test.txt`）を `data/labels/`（または環境変数 `PCONE_LABEL_DIR`）に配置。
3. **学習・推論パイプライン実行**
   ```bash
   # 1. 14x18 壁面ステッチ再結合キャッシュ生成
   python src/stitch_cache.py

   # 2. SDNET2018 D+P のみを用いた合法事前学習 (pretrained=False)
   python src/pretrain_sdnet.py --backbone convnext_nano --epochs 8 --max_per_epoch 10000 --batch_size 48
   python src/pretrain_sdnet.py --backbone resnet34d --epochs 8 --max_per_epoch 10000 --batch_size 64

   # 3. 異種パラダイム 5-fold CV 学習
   python src/train_fullwall_fcn.py --exp_name fullwall_r18_scratch --backbone resnet18 --multiscale --tta_scales 128,160 --epochs 85
   python src/train_fullwall_fcn.py --exp_name fullwall_convnext_nano_sdnet --backbone convnext_nano --sdnet_ckpt work/checkpoints/sdnet_dp_pretrain_convnext_nano.pt --multiscale --tta_scales 128,160 --epochs 55 --batch_size 6 --lr 8e-4 --pos_prob 0.58
   python src/train_tile_stitched.py --exp_name tile_stitched_r34d_sdnet --backbone resnet34d --sdnet_ckpt work/checkpoints/sdnet_dp_pretrain_resnet34d.pt --margin 128 --img_size 320 --epochs 24 --samples_per_epoch 1600 --batch_size 24 --lr 8e-4 --pos_ratio 0.36 --hard_neg_ratio 0.44 --tta_n 4

   # 4. 最終アンサンブル・物理後処理・出力検証
   python src/final_ensemble.py --models fullwall_r18_scratch,fullwall_convnext_nano_sdnet,tile_stitched_r34d_sdnet --out_name FINAL_SUBMISSION --make_sub
   ```

---

## 6. データセット出典

- Maguire, M., Dorafshan, S., & Thomas, R. J. (2018). *SDNET2018: A concrete crack image dataset for machine learning applications*. Utah State University. https://doi.org/10.15142/T3TD19
