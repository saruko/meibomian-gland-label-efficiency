# マイボーム腺セグメンテーションにおける基盤モデルのラベル効率

[English README](README.md)

このリポジトリには、マイボーム腺セグメンテーションのモデルを学習するのに注釈つきのマイボグラフィ画像が何枚必要かを調べた研究の、コード、固定した解析計画、結果を置いている。公開データ MGD-1K で、次の 4 モデルを学習画像 10、25、50、100 枚と全数で学習し（各枚数で無作為の部分集合を 5 つ）、比べた。

- M1：nnU-Net v2（2D）。事前学習なし
- M2：U-Net（ImageNet の ResNet34 エンコーダ）
- M3：SAM 2.1（Hiera-Base+）を LoRA で調整
- M4：DINOv2（ViT-B、レジスタつき）を LoRA と軽いデコーダで調整

セグメンテーションの精度（Dice ほか）に加えて、予測マスクから求めた腺面積比と自動 meiboscore を評価し、学習したモデルを再学習せずに外部データ CAMG に当てた。

論文は準備中である。出版後に引用をここに加える。

## 構成

| パス | 内容 |
| --- | --- |
| `analysis_plan.md` | 解析計画（日本語）。学習したモデルを test で評価する前の 2026-10-15 に固定した。末尾に逸脱の記録がある |
| `src/` | データの確認、分割、学習、推論、評価、統計、作図 |
| `tests/` | 合成データでの単体テスト（`pytest`） |
| `results/` | 結果の表（CSV、JSON）。画像ごとの指標を含む |
| `requirements.txt`、`requirements-freeze.txt` | パッケージと、解析に使った版 |

画像、マスク、meiboscore、モデルの重み、チェックポイント、予測マスクは含めていない。データセットの正解を復元できる結果のファイル（meiboscore を含むデータの一覧、MGD-1K と CAMG の画像ごとの腺面積比）も除いた。データと重みは配布元から入手する（下記）。

## 固定した解析計画

仮説、Holm 補正の対象とする 10 個の主要比較、Dice の同等の幅 ±0.02、感度分析は、val だけを使ったパイロットの後の 2026-10-15 に `analysis_plan.md` で固定した。固定版の SHA-256 は次のとおり。

```
92beaea119ab9a9978127d659c4c43a4bd320afaf5443b422684f833014f1284
```

このリポジトリのファイルは、次の 3 つの理由でこの値と一致しない。

1. 固定後の変更を、計画の定めに従って見出し「逸脱の記録」の下に追記した。
2. 公開の前に、著者の計算機のフォルダのパスを `<PLAN2_DATA>` などの置き換えの文字に変えた。
3. 公開の前に、MGD-1K の作成者に宛てた依頼文の案（付録 A）と、それを指す 2 か所の記述を除いた。

ほかの文は変えていない。

ファイルは Windows の改行（CRLF）のまま保存し、`.gitattributes` でチェックアウト時にも変えないようにしている。

## 環境

- Python 3.12。Windows 11、NVIDIA RTX 5080 1 枚、PyTorch 2.11.0+cu128 で動作を確認した。nnU-Net の一部は Google Colab（Tesla T4）で実行した（`results/colab_plans.csv` と逸脱の記録を参照）。
- CUDA 版の PyTorch を先に入れ、`requirements.txt` のパッケージを入れる。解析に使った版は `requirements-freeze.txt` にある。

## データと重み

大きなファイルはリポジトリの外の、環境変数 `PLAN2_DATA` で指定したフォルダに置く。未設定ならスクリプトは止まる。途中の出力（`processed/`、`nnunet/`、`checkpoints/`、`preds/`、`preds_val/`）も同じフォルダの下に作る。

| 項目 | 入手先 | `$PLAN2_DATA` の下の置き場所 |
| --- | --- | --- |
| MGD-1K（赤外マイボグラフィ 1,000 枚、腺と眼瞼のマスク、meiboscore） | https://github.com/MGD1K/MGD1k（`git lfs clone`。解析はコミット `b7e3ec9`） | `raw/Expore MGD1k Dataset/` |
| CAMG（外部データ） | figshare、doi:10.6084/m9.figshare.27601101（version 7） | `CAMG dataset/` |
| SAM 2.1、DINOv2、SAM、MedSAM の重み | Hugging Face の `facebook/sam2.1-hiera-base-plus`、`facebook/dinov2-with-registers-base`、`facebook/sam-vit-base`、`wanglab/medsam-vit-base` | Hugging Face のキャッシュに自動で入る |

`raw/` の下のフォルダ名は配布元の綴りのままにしている。各データセットの利用条件に従い、原著を引用する（`LICENSE-CC-BY-4.0.md` を参照）。

## 解析の再現

`PLAN2_DATA` を設定し、`src/` でスクリプトを実行する（PowerShell では `$env:PLAN2_DATA = "D:\data\plan2"`）。

```bash
export PLAN2_DATA=/path/to/plan2_data
cd src
```

1. **データの確認と分割**
   - `python p2_verify_data.py`：枚数、大きさ、ファイル名、マスクの値、meiboscore の表を確かめ、満たさなければ止まる。
   - `python p2_split.py`：グループ単位で分割し（test 20%、val 10%、train 70%）、学習用の部分集合を抜き出す。
   - `python p2_prepare.py`：眼瞼の範囲で切り出し、nnU-Net のデータセットを書き出す。
   - `python -m pytest ../tests`：単体テスト。
2. **パイロット**（val だけ）：`python p2_pilot.py --models unet sam2 dino --nnunet` で反復数を選ぶ。選んだ値は `p2_config.ITERS` に固定してある。
3. **学習なしの比較対象**：`python p2_zeroshot.py --split test` で SAM、MedSAM、SAM 2.1 を学習なしで当てる。
4. **学習と推論**（モデルごとに 21 条件）
   - nnU-Net：条件ごとに `python p2_nnunet.py --n N --seed s --split test`。
   - M2〜M4：`python p2_main.py --models unet sam2 dino`。`p2_train.py` と `p2_predict.py` を呼び、済んだ条件は飛ばす。計画が固定と記されていなければ動かない。
5. **評価と統計**
   - `python p2_metrics.py --split test`：画像ごとの指標。
   - `python p2_clinical.py`：腺面積比、meiboscore の区切り値、評価者との一致。
   - `python p2_stats.py`：主要比較（グループ単位のブートストラップ 2,000 回）と副次解析。
   - `python p2_tables.py`：まとめの表（感度分析を含む）。
6. **感度分析**
   - 自動の眼瞼マスク：`python p2_nnunet.py --eyelid`、`python p2_prepare.py --autolid` の後、N = 50 と全数で学習・推論のコマンドに `--autolid` をつけて実行し、`python p2_metrics.py --split test` と `python p2_clinical.py --autolid` を実行する。
   - nnU-Net の 1,000 エポック：`python p2_nnunet.py --n full --seed 0 --split test --epochs 1000`。
7. **外部データ**：`python p2_camg.py` で学習したモデルを CAMG に当てる。
8. **作図**：`python p2_plot.py` で `figures/` に図を描く。

GPU の結果は、機器とライブラリの版によってわずかに変わることがある。

## 主な結果のファイル

| ファイル | 内容 |
| --- | --- |
| `primary_comparisons.csv` | 10 個の主要比較（学習枚数ごとの M3・M4 対 M1）と Holm 補正後の p 値 |
| `label_efficiency.csv`、`min_n.csv` | モデル・学習枚数ごとの指標の平均と、全数の nnU-Net との Dice の差が 0.02 以内になる最小の枚数 |
| `secondary_comparisons.csv`、`strata.csv` | 副次の比較と、上下眼瞼・meiboscore 別の結果 |
| `icc_bland_altman*.csv` | 腺面積比の一致（ICC(2,1)、Bland–Altman） |
| `meiboscore_agreement*.csv`、`meiboscore_cutpoints.json` | 自動 meiboscore と評価者の一致、区切り値 |
| `per_image_metrics*.csv` | 全モデル・全条件の画像ごとの指標 |
| `table_s_sensitivity.csv`、`*_autolid.csv` | 感度分析 |
| `camg_qc.csv`、`camg_summary.csv` | 外部データ：画像とマスクの位置の確認と、まとめの結果 |
| `pilot_*.csv`、`train_log.csv`、`infer_time.csv`、`table3_compute.csv` | パイロット、学習の記録、計算量 |

## ライセンス

- ソースコード（`src/`、`tests/`）：MIT License（`LICENSE`）
- 解析計画と結果（`analysis_plan.md`、`results/`）：CC BY 4.0（`LICENSE-CC-BY-4.0.md`）
- CC BY 4.0 の対象はこの研究で作ったものだけである。MGD-1K と CAMG は配布元の条件に従う。nnU-Net、SAM 2.1、DINOv2、SAM、MedSAM とその重みは含めておらず、それぞれのライセンスに従う。
