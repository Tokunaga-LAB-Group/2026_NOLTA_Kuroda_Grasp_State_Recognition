# Grasp State Recognition

**論文タイトル**：Grasp-State Recognition from Overhead-View Images with Vision-Language Models: An Accuracy-Robustness Trade-off under Environmental Changes

**DOI**：[10.1587/nolta.2026NHP0005](https://doi.org/10.1587/nolta.2026NHP0005)

把持状態（`0`: 把持、`1`: 非把持）を画像から判定する実験コードです。ResNet50 の特徴量と SVM を使う教師あり学習、および MetaCLIP の画像・テキスト間コサイン類似度による推論を実行できます。

## 公開ファイル

| パス | 内容 |
|---|---|
| `src/train.py` | ImageNet 学習済み ResNet50 を固定して特徴抽出し、SVM を学習 |
| `src/test.py` | 保存済み SVM による推論と評価 |
| `src/CLIP_cosine similarity.py` | MetaCLIP による類似度とマージンの出力 |
| `src/Result_check.py` | CLIP 結果と正解 CSV を照合し、評価指標と ROC を保存 |
| `shell/` | 上記の学習・推論をバックグラウンドで起動するシェル |
| `csv/` | 教師あり学習の条件別画像リスト |
| `results/Supervsed_Learning/` | 学習済み SVM、学習設定、評価結果（ディレクトリ名はこの綴り） |
| `results/CLIP_csv/`, `results/CLIP_result/` | CLIP 評価用の正解 CSV と既存の結果 |

## 取得した実験環境の情報

2026-12-15 に、既存の Conda 環境 `py311_tf213` でローカル補助スクリプト `src/_check_experiment_env.py` を実行して取得した値です。環境名に含まれる数字ではなく、スクリプトの実測値を記載しています。

| 項目 | 取得値 |
|---|---|
| OS | Ubuntu 24.04.4 LTS |
| アーキテクチャ | x86_64 |
| Linux カーネル | 6.8.0-146-generic |
| Python | 3.11.12 |
| GPU | NVIDIA GeForce RTX 2080 Ti × 8 |
| NVIDIA ドライバ | 570.124.06 |

以下は同じ環境から取得したパッケージのバージョンです。

| パッケージ | バージョン |
|---|---|
| numpy | 1.26.4 |
| pandas | 2.2.3 |
| matplotlib | 3.10.1 |
| pillow | 11.2.1 |
| tensorflow | 2.19.1 |
| keras | 3.12.0 |
| scikit-learn | 1.6.1 |
| scipy | 1.15.2 |
| joblib | 1.4.2 |
| threadpoolctl | 3.6.0 |
| torch | 2.8.0（モジュールの報告値: `2.8.0+cu128`） |
| torchvision | 0.23.0 |
| open-clip-torch | 3.2.0 |
| timm | 1.0.20 |

| フレームワーク | ビルド時の CUDA | cuDNN の報告値 |
|---|---|---|
| TensorFlow | 12.5.1 | `9` |
| PyTorch | 12.8 | `91002`（`torch.backends.cudnn.version()` の返却値） |

CUDA は各フレームワークのビルド情報です。OS 側にインストールされた CUDA Toolkit のバージョン、および TensorFlow 側の cuDNN の詳細なバージョンは、この取得結果からは確認できません。

補助スクリプトが手元にある場合は、調べたい Python 環境を有効にして次のように再取得できます。

```bash
python -B src/_check_experiment_env.py --pipeline all
# 個別に調べる場合は --pipeline svm または --pipeline metaclip
```

先頭が `_` のファイルは `.gitignore` の対象のため、この補助スクリプトは Git 管理に含まれていません。公開コードの学習・推論を実行するための必須ファイルではありません。

## 実行準備

以下は Linux と Conda を使うセットアップ例です。以降のコマンドはリポジトリのルートで実行してください。主要パッケージは上記の実測バージョンに合わせています。

新規環境では、TensorFlow と PyTorch の GPU ランタイム依存を分けるため、SVM 用と MetaCLIP 用を別々に作成します。GPU を使う環境には NVIDIA ドライバが必要です。まず `nvidia-smi` で利用可能な GPU とドライバを確認してください。MetaCLIP の公開コードは CUDA が利用できない場合に終了するため、CPU では実行できません。

### ResNet50 + SVM 用

```bash
conda create -n nolta-svm python=3.11.12 pip
conda activate nolta-svm

python -m pip install \
  "tensorflow[and-cuda]==2.19.1" "keras==3.12.0" \
  "numpy==1.26.4" "pandas==2.2.3" "pillow==11.2.1" \
  "scikit-learn==1.6.1" "scipy==1.15.2" \
  "joblib==1.4.2" "threadpoolctl==3.6.0"
python -m pip check
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

GPU 依存の導入には [TensorFlow 公式の pip インストール手順](https://www.tensorflow.org/install/pip)の `and-cuda` を使います。SVM 系統を CPU で動かす場合は、上の `tensorflow[and-cuda]==2.19.1` を `tensorflow==2.19.1` に置き換えられます。

収録済み SVM モデル 11 個には、保存時の scikit-learn バージョンとして `1.6.1` が記録されています。上の例もこのバージョンを指定しています。

## 実験の流れ

実行前に、[実行準備](#実行準備)と[入力データの準備](#入力データの準備)を済ませてください。

| 目的 | 実行順 | 評価に使うファイル |
|---|---|---|
| MetaCLIP を評価する | `shell/CLIP_cosine similarity.sh` → `src/Result_check.py` | 推論で出力した `clip_results.csv` と、同じテスト条件の正解 CSV |
| ResNet50 + SVM を学習して評価する | `shell/train.sh` → `shell/test.sh` | 学習で作成した `models/svm_classifier.pkl` |
| 収録済み SVM で論文の通常条件を評価する | [収録済みモデルによる評価](#収録済みモデルによる評価)を実行 | 公開済みの `sampling100+300` モデル（学習不要） |

### MetaCLIP と結果評価用

```bash
conda create -n nolta-metaclip python=3.11.12 pip
conda activate nolta-metaclip

python -m pip install "torch==2.8.0" "torchvision==0.23.0" \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install \
  "open-clip-torch==3.2.0" "timm==1.0.20" \
  "numpy==1.26.4" "pandas==2.2.3" \
  "matplotlib==3.10.1" "pillow==11.2.1" \
  "scikit-learn==1.6.1" "scipy==1.15.2" \
  "joblib==1.4.2" "threadpoolctl==3.6.0"
python -m pip check
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

PyTorch と torchvision の組み合わせ、および CUDA 12.8 版の取得先は [PyTorch 公式の過去バージョン用手順](https://pytorch.org/get-started/previous-versions/#v280)に基づきます。`torch.cuda.is_available()` が `True` になる環境で推論してください。`matplotlib` はクロップ用モジュール `src/clop.py` の読み込みにも必要です。

ResNet50 の ImageNet 重みと MetaCLIP の事前学習済み重みは、この Git リポジトリには含まれません。重みがキャッシュにない初回実行では、ダウンロード用のネットワーク接続が必要です。

## 入力データの準備

画像・動画の `dataset/` と `dataset2/` は Git 管理に含まれません。別途用意した画像を、各入力フォルダ直下の `0/`（把持）と `1/`（非把持）に配置してください。公開シェルが参照する配置は次のとおりです。

```text
dataset2/
├── train/
│   └── sampling100+100/
│       ├── 0/  （把持画像）
│       └── 1/  （非把持画像）
└── test/
    └── test_sampling/
        ├── 0/  （把持画像）
        └── 1/  （非把持画像）
```

論文の実験を再現する場合は、元動画から抽出したフレーム全体を 1080 × 1080 ピクセルにリサイズした画像を使用してください。MetaCLIP の `--crop_size 1080` は、入力画像の中央を 1080 × 1080 ピクセルで切り出す設定です。元の 2048 × 2048 ピクセルの画像を直接入力すると、周辺が切り落とされます。

教師あり学習の画像リストは [Training splits](csv/Training%20splits.md) を参照してください。`sampling100+100` から `sampling100+300` まで、把持 100 枚・非把持 100～300 枚の 11 条件を収録しています。CSV の `image_path` は対応する `sampling...` フォルダからの相対パスです。

`train.py` は CSV を直接読み込まず、指定フォルダの `0/` と `1/` の画像を列挙します。各条件を再現する場合は、CSV の画像リストと一致する画像を配置してください。

MetaCLIP の `--strict` を使う場合は、`kiban_video5_0000.png` のように、動画番号 `video5` と末尾のフレーム番号 `_0000` を含む名前が必要です。画像はクラス番号、動画番号、フレーム番号の順に処理されます。

## ResNet50 + SVM の実行例

### 学習

```bash
conda activate nolta-svm
python src/train.py \
  --gpu 0 \
  --train_data_path "dataset2/train/sampling100+100" \
  --save_path "results/Supervsed_Learning/train/example_sampling100+100" \
  --resize 256 256 \
  --batch_size 32 \
  --C 10
```

ImageNet 学習済み ResNet50 を固定し、グローバル平均プーリング後の特徴量で SVM を学習します。SVM の設定は `kernel=rbf`、`gamma=scale`、`class_weight=balanced` です。

指定した保存先に `models/svm_classifier.pkl`、`train_info.json`、`label_info.txt` を出力します。上の例は収録済みモデルとは別の保存先を使います。

### 収録済みモデルによる評価

```bash
conda activate nolta-svm
python src/test.py \
  --gpu 0 \
  --test_data_path "dataset2/test/test_sampling" \
  --svm_model_path "results/Supervsed_Learning/train/2026-1-15_TRAIN_sampling100+300/models/svm_classifier.pkl" \
  --save_path "results/Supervsed_Learning/test/example_sampling100+300" \
  --resize 256 256
```

自分で学習したモデルを使う場合は、`--svm_model_path` を学習時の保存先の `models/svm_classifier.pkl` に変更してください。`--resize` は学習時の設定に合わせます。

出力は `metrics.txt`、`predictions.csv`、`label_info.txt` です。評価指標は把持（`0`）を正例として計算します。`predictions.csv` には画像パス、正解・予測ラベル、SVM の決定関数値、絶対マージン、正誤を保存します。

## MetaCLIP の実行例

### コサイン類似度の出力

ファイル名に空白があるため、Python ファイルのパスを引用符で囲んでください。

```bash
conda activate nolta-metaclip
python "src/CLIP_cosine similarity.py" \
  --input_dir "dataset2/test/test_sampling" \
  --output_csv "results/CLIP_result/example_test_sampling/clip_results.csv" \
  --gpu 0 \
  --crop_size 1080 \
  --model "ViT-L-14-quickgelu" \
  --pretrained "metaclip_fullcc" \
  --text_grasp "Held object." \
  --text_non_grasp "Not held object." \
  --strict
```

中央の 1080 × 1080 ピクセルをクロップした後、モデルの前処理を適用します。モデル名、重み、プロンプトは公開シェルに合わせています。プロンプトの句読点も上記の指定どおりです。

出力 CSV の列は `Image`、`grasp_cos`、`non_grasp_cos`、`margin` です。`margin = grasp_cos - non_grasp_cos` で、大きいほど把持寄りのスコアです。softmax による確率への変換は行いません。

### 正解 CSV との照合・評価

```bash
conda activate nolta-metaclip
python src/Result_check.py \
  --result_path "results/CLIP_result/example_test_sampling/clip_results.csv" \
  --annotation_path "results/CLIP_csv/marge/merged_annotations_2026_1_5_kiban_test.csv" \
  --output_csv "results/CLIP_result/example_test_sampling/evaluation.csv" \
  --output_roc_grasp "results/CLIP_result/example_test_sampling/roc_grasp.png"
```

この正解 CSV は `test_sampling` に対応します。別の画像集合を評価する場合は、`Image,Annotation` 列を持つ正解 CSV を用意してください。画像はパス末尾の `0/ファイル名` または `1/ファイル名` で照合するため、収録 CSV の古い絶対パスを書き換える必要はありません。両 CSV の画像キーは重複がなく、集合が一致する必要があります。

`margin > 0` を把持（`0`）、それ以外を非把持（`1`）として判定します。把持を正例とする混同行列、Accuracy、Precision、Recall、F1、AUC をレポート CSV に、ROC 曲線を PNG に保存します。

## テスト条件ごとの正解ラベルと評価結果

論文で比較した4つのテスト条件について、正解ラベルと保存済みの評価結果を示します。SVM の結果は、`sampling100+300`（把持100枚・非把持300枚）で学習したモデルによるものです。

| テスト条件 | 正解ラベル | SVM | MetaCLIP |
|---|---|---|---|
| 通常条件 | [CSV](results/CLIP_csv/marge/merged_annotations_2026_1_5_kiban_test.csv) | [評価指標](results/Supervsed_Learning/test/nomal/2026-1-15_kiban_TEST_sampling100+300/metrics.txt) | [評価レポート](results/CLIP_result/2026-1-7_test.csv) |
| 背景・外観の変化 | [CSV](results/CLIP_csv/marge/merged_annotations_2026_1_5_kiban_test2.csv) | [評価指標](results/Supervsed_Learning/test/add/2026-1-15_kiban_TEST2_sampling100+300/metrics.txt) | [評価レポート](results/CLIP_result/2026-1-7_test2.csv) |
| 暗条件 | [CSV](results/CLIP_csv/marge/merged_annotations_2026_1_5_kiban_test_dark.csv) | [評価指標](results/Supervsed_Learning/test/add/2026-1-15_kiban_TEST_dark_sampling100+300/metrics.txt) | [評価レポート](results/CLIP_result/2026-1-7_test_dark.csv) |
| 照明方向の変更 | [CSV](results/CLIP_csv/marge/merged_annotations_2026_1_5_kiban_test_45.csv) | [評価指標](results/Supervsed_Learning/test/add/2026-1-15_kiban_TEST_45_sampling100+300/metrics.txt) | [評価レポート](results/CLIP_result/2026-1-7_test_45.csv) |

論文の表 II で、B（Diversity）・C（Dark）・D（Uniformity）の各条件に付けた動画番号 1〜4 は、公開 CSV の画像ファイル名に含まれる `video5`〜`video8` に順に対応します（1→5、2→6、3→7、4→8）。
MetaCLIP の評価レポートは、評価指標を集計した CSV です。`Result_check.py` の `--result_path` には、MetaCLIP の推論で出力した画像ごとのスコア CSV を指定してください。

## 既存シェルを使う場合

目的に合った Conda 環境を有効にして、次のコマンドで起動できます。

```bash
conda activate nolta-svm
bash shell/train.sh
bash shell/test.sh

# GPU 3 を使える場合
conda activate nolta-metaclip
bash "shell/CLIP_cosine similarity.sh"
```

| シェル | 使用する GPU | 結果保存先 | ログ |
|---|---|---|---|
| `shell/train.sh` | 0 | `results/Supervsed_Learning/train/train_sampling/` | `logs/train_sampling/training_phase.log` |
| `shell/test.sh` | 0 | `results/Supervsed_Learning/test/test_sampling_SVM_sampling100+100/` | `logs/test_sampling_SVM_sampling100+100/test.log` |
| `shell/CLIP_cosine similarity.sh` | 3 | `results/CLIP_result/CLIP_cosine_similarity_test_sampling/` | `logs/CLIP_cosine_similarity_test_sampling/clip.log` |

シェルは `nohup` でバックグラウンド起動するため、進行状況と終了はログで確認してください。`test.sh` は収録済みの `sampling100+100` モデルを参照します。入力パス・保存先・GPU を変える場合や、MetaCLIP を GPU 0 で動かす場合は、上記の Python 直接実行例で引数を指定できます。
