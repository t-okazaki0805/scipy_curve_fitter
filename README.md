# scipy_curve_fitter

`scipy.optimize.curve_fit` を使用して、1次元および2次元のサンプルデータに各種数学モデルをフィッティングし、推定パラメータ（標準誤差付き）の出力と Matplotlib によるグラフ画像の保存を行うプログラムです。

## 実装されているモデル（`FitModels`）

### 1次元モデル
- **比例関数** (`proportional`): $y = a x$
- **一次関数** (`linear`): $y = a x + b$
- **双曲線正接関数** (`tanh_model`): $y = a \tanh(b x)$
- **二次関数** (`parabola`): $y = a x^2$
- **ガウス関数** (`gaussian`): 正規分布曲線
- **von Mises 分布** (`von_mises`): 角度データの分布フィッティング（通常座標と極座標の両方で出力）

### 2次元モデル
- **2次元ガウス関数** (`gaussian_2d`): ノイズを含む2次元ガウス分布のサンプルデータを生成してフィッティングし、観測データとフィット結果（1σ 楕円・中心・推定パラメータ）を並べて可視化

## 依存パッケージ

`requirements.txt` に記載のパッケージを使用します。

- `numpy==2.5.5`
- `scipy==1.18.1`
- `matplotlib==3.11.2`

## セットアップと実行方法

```bash
pip install -r requirements.txt
python main.py
```

実行すると、各モデルのフィッティング結果（推定パラメータ ± 標準誤差）が標準出力に表示され、グラフ画像が `output/` ディレクトリに保存されます。

## 出力ファイル一覧

`python main.py` を実行すると、`output/` 配下に以下の画像が生成されます。

| ファイル名 | 内容 |
| --- | --- |
| `output/proportional_fit.png` | 比例関数フィッティング |
| `output/linear_fit.png` | 線形関数フィッティング |
| `output/tanh_fit.png` | 双曲線正接関数フィッティング |
| `output/parabola_fit.png` | 二次関数フィッティング |
| `output/gaussian_fit.png` | ガウス関数フィッティング |
| `output/von_mises_fit.png` | von Mises 分布フィッティング |
| `output/von_mises_polar.png` | von Mises 分布（極座標表示） |
| `output/gaussian_2d_fit.png` | 2次元ガウス分布とフィッティング結果 |

## コード構成

- `main.py`
  - `configure_japanese_font()`: Matplotlib 用の日本語フォント候補（`Noto Sans CJK JP`, `Hiragino Sans`, `Yu Gothic`, `Meiryo`）を設定
  - `FitModels`: フィッティングに使用する数学モデルを定義するクラス
  - `CurveFitter`: 1次元・2次元のカーブフィッティングおよびプロット画像保存を行うクラス
  - `build_1d_fit_configs()` / `build_von_mises_config()`: 各モデルのサンプルデータ・初期パラメータ・描画設定を構築
  - `run_1d_fit_workflow()` / `run_von_mises_fit_workflow()` / `run_2d_gaussian_fit_workflow()`: フィッティングから可視化・結果出力までの一連のワークフローを実行
- `requirements.txt`: 依存ライブラリ一覧
