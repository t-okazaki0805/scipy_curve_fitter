from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from scipy.optimize import curve_fit
from scipy.special import jv

JAPANESE_FONT_CANDIDATES = [
    'Noto Sans CJK JP',
    'Hiragino Sans',
    'Yu Gothic',
    'Meiryo',
]


def configure_japanese_font():
    """Matplotlibの日本語フォント設定を適用"""
    plt.rcParams.update({
        'font.sans-serif': JAPANESE_FONT_CANDIDATES,
        'axes.unicode_minus': False,
    })


class FitModels:
    """フィッティングに使用する数学モデル定義クラス"""
    
    @staticmethod
    def proportional(x, slope):
        """比例関数: y = slope * x"""
        return slope * x

    @staticmethod
    def linear(x, slope, intercept):
        """一次関数: y = slope * x + intercept"""
        return slope * x + intercept

    @staticmethod
    def tanh_model(x, amplitude, rate):
        """双曲線正接関数: y = amplitude * tanh(rate * x)"""
        return amplitude * np.tanh(rate * x)

    @staticmethod
    def parabola(x, coefficient):
        """二次関数: y = coefficient * x^2"""
        return coefficient * x**2

    @staticmethod
    def gaussian(x, amplitude, mean, std_dev):
        """ガウス関数（正規分布）"""
        return amplitude * np.exp(-((x-mean)**2)/(2*std_dev**2))

    @staticmethod
    def gaussian_2d(xy_grid, amplitude, sigma_x, sigma_y, mu_x, mu_y):
        """2次元ガウス関数"""
        x_grid, y_grid = xy_grid
        z_values = amplitude * np.exp(-((x_grid-mu_x)**2)/(2*sigma_x**2) - ((y_grid-mu_y)**2)/(2*sigma_y**2))
        return z_values.ravel()

    @staticmethod
    def von_mises(x, amplitude, concentration, location):
        """von Mises分布"""
        return amplitude * np.exp(concentration * np.cos(x - location))/(2*np.pi*jv(0, concentration))


class CurveFitter:
    """カーブフィッティングと結果の可視化を行うクラス"""
    
    def __init__(self, output_dir="output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def fit_1d_curve(self, model_func, xy_data, initial_params):
        """1次元データのフィッティングを実行し、最適パラメータと標準誤差を返す"""
        x_observed, y_observed = xy_data
        optimized_params, covariance = curve_fit(model_func, x_observed, y_observed, p0=initial_params)
        param_errors = np.sqrt(np.diag(covariance))
        return optimized_params, param_errors

    def plot_and_save_1d(self, xy_data, fitted_y, eval_points, filename, title=None, xlabel="X", ylabel="Y", polar=False, fit_label='フィッティング曲線'):
        """1次元フィッティング結果をプロットして画像保存"""
        fig, ax = self._create_1d_axes(xlabel, ylabel, polar)
        ax.scatter(xy_data[0], xy_data[1], color='red', label='データ点')
        ax.plot(eval_points, fitted_y, label=fit_label)
        
        if title:
            ax.set_title(title)
        ax.legend()
        
        self._save_figure(fig, filename)

    def generate_gaussian_2d_sample_data(self):
        """テスト用の2次元ガウス分布データ（ノイズあり）を生成"""
        x_grid, y_grid = np.meshgrid(np.linspace(-5, 5, 100), np.linspace(-5, 5, 100))
        true_amplitude = 8
        true_sigma_x, true_sigma_y = 2.0, 2.0
        true_mu_x, true_mu_y = 1.0, -1.5
        
        true_z = FitModels.gaussian_2d(
            (x_grid, y_grid), 
            true_amplitude, 
            true_sigma_x, 
            true_sigma_y, 
            true_mu_x, 
            true_mu_y
        )
        observed_z = true_z + np.random.normal(scale=0.2, size=true_z.shape)
        return x_grid, y_grid, observed_z

    def fit_gaussian_2d(self, grid_data):
        """与えられた2次元データに対してガウス関数のフィッティングを実行"""
        x_grid, y_grid, observed_z = grid_data
        xy_grid = np.array([x_grid, y_grid])
        
        optimized_params, covariance = curve_fit(FitModels.gaussian_2d, xy_grid, observed_z)
        param_errors = np.sqrt(np.diag(covariance))
        
        return optimized_params, param_errors

    def plot_and_save_gaussian_2d(self, optimized_params, grid_data, filename="gaussian_2d_fit.png"):
        """2次元ガウス関数のフィッティング結果を可視化して保存"""
        x_grid, y_grid, observed_z = grid_data
        fig, (ax_raw, ax_fit) = plt.subplots(1, 2, figsize=(16, 8))

        self._plot_gaussian_2d_raw(fig, ax_raw, x_grid, y_grid, observed_z)
        self._plot_gaussian_2d_fit(ax_fit, x_grid, y_grid, observed_z, optimized_params)

        self._save_figure(fig, filename, message_prefix="2次元ガウスフィッティングの結果を保存しました")

    def _create_1d_axes(self, xlabel, ylabel, polar):
        """1次元プロット用のFigureとAxes（通常座標または極座標）を生成"""
        if polar:
            return plt.subplots(figsize=(8, 8), subplot_kw={'projection': 'polar'})

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        return fig, ax

    def _plot_gaussian_2d_raw(self, fig, ax_raw, x_grid, y_grid, observed_z):
        """2次元ガウス分布の観測データ（ノイズあり）を描画"""
        heatmap = ax_raw.pcolormesh(x_grid, y_grid, observed_z.reshape(x_grid.shape), cmap="plasma")
        ax_raw.set_title('2次元ガウス分布 (ノイズあり)')
        ax_raw.set_xlabel('X')
        ax_raw.set_ylabel('Y')
        fig.colorbar(heatmap, ax=ax_raw)

    def _plot_gaussian_2d_fit(self, ax_fit, x_grid, y_grid, observed_z, optimized_params):
        """2次元ガウスフィッティングの1σ楕円・中心・パラメータを描画"""
        amplitude, sigma_x, sigma_y, mu_x, mu_y = optimized_params

        theta = np.linspace(0, 2*np.pi, 100)
        ellipse_x = sigma_x * np.cos(theta) + mu_x
        ellipse_y = sigma_y * np.sin(theta) + mu_y

        ax_fit.pcolormesh(x_grid, y_grid, observed_z.reshape(x_grid.shape), cmap="plasma")
        ax_fit.plot(ellipse_x, ellipse_y, 'w-', linewidth=2, label='フィット楕円 (1σ)')
        ax_fit.set_aspect(1)
        ax_fit.plot(mu_x, mu_y, marker="*", ms=20, color="white", label='フィット中心')
        ax_fit.set_title('2次元ガウスフィッティング結果')
        ax_fit.set_xlabel('X')
        ax_fit.set_ylabel('Y')
        ax_fit.legend()

        param_summary = f"A={amplitude:.2f}, σx={sigma_x:.2f}, σy={sigma_y:.2f}\nμx={mu_x:.2f}, μy={mu_y:.2f}"
        ax_fit.text(0.05, 0.95, param_summary, transform=ax_fit.transAxes,
                  color='white', fontsize=10, verticalalignment='top',
                  bbox=dict(boxstyle='round', facecolor='black', alpha=0.6))

    def _save_figure(self, fig, filename, message_prefix="グラフを保存しました"):
        """図のレイアウト調整・画像保存・クローズ・ログ出力を行う"""
        output_path = self.output_dir / filename
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"{message_prefix}: {output_path}")


def build_1d_fit_configs():
    """1次元フィッティング用のモデル設定一覧を生成"""
    return [
        {
            "model_func": FitModels.proportional,
            "xy_data": np.array([[1, 2, 3, 4, 5], [2, 4.2, 5.3, 8, 10.1]]),
            "initial_params": [2],
            "filename": "proportional_fit.png",
            "title": "比例関数フィッティング (y = ax)",
            "result_label": "比例関数フィッティング",
            "param_names": ["傾き a"],
            "fit_label": "フィッティング直線"
        },
        {
            "model_func": FitModels.linear,
            "xy_data": np.array([[0, 1, 2, 3, 4, 5], [2, 4, 6.2, 7.3, 10, 12.1]]),
            "initial_params": [2, 2],
            "filename": "linear_fit.png",
            "title": "線形関数フィッティング (y = ax + b)",
            "result_label": "線形関数フィッティング",
            "param_names": ["傾き a", "切片 b"],
            "fit_label": "フィッティング直線"
        },
        {
            "model_func": FitModels.tanh_model,
            "xy_data": np.array([[1, 2, 3, 4, 5], [1, 2, 2.5, 3, 3]]),
            "initial_params": [3, 0.6],
            "filename": "tanh_fit.png",
            "title": "双曲線正接関数フィッティング (y = a·tanh(bx))",
            "result_label": "双曲線正接関数フィッティング",
            "param_names": ["振幅 a", "傾き調整 b"]
        },
        {
            "model_func": FitModels.parabola,
            "xy_data": np.array([[1, 2, 3, 4, 5], [1, 4.1, 8.8, 15, 24.6]]),
            "initial_params": [1],
            "filename": "parabola_fit.png",
            "title": "二次関数フィッティング (y = ax²)",
            "result_label": "二次関数フィッティング",
            "param_names": ["係数 a"]
        },
        {
            "model_func": FitModels.gaussian,
            "xy_data": np.array([
                [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5],
                [0, 0.5, 2.5, 4.5, 6, 7, 6.5, 4.5, 2.4, 0.5, 0]
            ]),
            "initial_params": [7, 2.5, 1],
            "filename": "gaussian_fit.png",
            "title": "ガウス関数フィッティング",
            "result_label": "ガウス関数フィッティング",
            "param_names": ["振幅 a", "平均 μ", "標準偏差 σ"]
        }
    ]


def build_von_mises_config():
    """von Mises分布フィッティング用の設定を生成"""
    return {
        "model_func": FitModels.von_mises,
        "xy_data": np.array([
            np.linspace(0, 2*np.pi, 15),
            [0.01, 0.01, 0.01, 0.025, 0.025, 0.04, 0.05, 0.07, 0.07, 0.05, 0.04, 0.025, 0.01, 0.025, 0.025]
        ]),
        "initial_params": [0.1, 1, 0],
        "filename": "von_mises_fit.png",
        "title": "von Mises分布フィッティング",
        "result_label": "von Mises分布フィッティング",
        "param_names": ["振幅 a", "集中パラメータ κ", "位置パラメータ μ"],
        "eval_points": np.linspace(0, 2*np.pi, 500),
        "xlabel": "角度 (rad)",
        "ylabel": "確率密度"
    }


def print_fit_results(header, param_names, optimized_params, param_errors, delimiter=" = ", show_divider=False):
    """フィッティングで推定したパラメータと標準誤差を出力"""
    print(f"\n{header}:")
    if show_divider:
        print("-" * 40)
    for name, value, error in zip(param_names, optimized_params, param_errors):
        print(f"{name}{delimiter}{value:.6f} ± {error:.6f}")
    if show_divider:
        print("-" * 40)


def run_1d_fit_workflow(fitter, model_func, xy_data, initial_params, filename, title, result_label, param_names, eval_points=None, xlabel="X", ylabel="Y", polar=False, fit_label='フィッティング曲線'):
    """1次元データのフィッティング、プロット、パラメータ表示を行う共通ワークフロー"""
    if eval_points is None:
        eval_points = np.linspace(0, 5, 500)
        
    optimized_params, param_errors = fitter.fit_1d_curve(
        model_func,
        xy_data,
        initial_params
    )
    fitted_y = model_func(eval_points, *optimized_params)
    
    fitter.plot_and_save_1d(
        xy_data, 
        fitted_y, 
        eval_points, 
        filename,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        polar=polar,
        fit_label=fit_label
    )
    
    print_fit_results(f"{result_label}結果", param_names, optimized_params, param_errors)
    return fitted_y, optimized_params, param_errors


def run_2d_gaussian_fit_workflow(fitter):
    """2次元ガウス関数のフィッティング実行と結果表示"""
    grid_data = fitter.generate_gaussian_2d_sample_data()
    optimized_params, param_errors = fitter.fit_gaussian_2d(grid_data)
    fitter.plot_and_save_gaussian_2d(optimized_params, grid_data)
    
    param_names = ["振幅", "σx", "σy", "μx", "μy"]
    print_fit_results("2D Gaussianフィッティング結果", param_names, optimized_params, param_errors, delimiter=": ", show_divider=True)


def run_von_mises_fit_workflow(fitter):
    """von Mises分布のフィッティングと通常・極座標プロット出力を実行"""
    von_mises_config = build_von_mises_config()

    fitted_y, _, _ = run_1d_fit_workflow(fitter, **von_mises_config)

    fitter.plot_and_save_1d(
        von_mises_config["xy_data"],
        fitted_y,
        von_mises_config["eval_points"],
        'von_mises_polar.png',
        title="von Mises分布 (極座標表示)",
        polar=True
    )


def main():
    configure_japanese_font()
    fitter = CurveFitter(output_dir="output")

    # 1次元モデル（基本）のフィッティングをループ実行
    for config in build_1d_fit_configs():
        run_1d_fit_workflow(fitter, **config)

    # 1次元モデル（極座標を含む von Mises 分布）のフィッティング実行
    run_von_mises_fit_workflow(fitter)

    # 2次元ガウスフィッティングの実行
    run_2d_gaussian_fit_workflow(fitter)


if __name__ == "__main__":
    main()



