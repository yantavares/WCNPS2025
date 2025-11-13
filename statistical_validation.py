"""
Statistical Validation of Model Predictions

This module provides comprehensive statistical validation of machine learning model predictions
for electricity demand forecasting. It automatically analyzes prediction files, performs
statistical tests to compare model performance, and generates detailed reports and visualizations.

The validation includes:
- Model comparison within the same configuration (Wilcoxon signed-rank test + paired t-test)
- Mode comparison (BASIC vs FULL feature sets)
- Performance metrics calculation (MAE, RMSE, MAPE)
- Automatic offset correction for prediction alignment
- Professional reports and publication-quality visualizations

Author: WCNPS 2025 Research Team
"""

import os
import glob
import warnings
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

warnings.filterwarnings('ignore')
sns.set_style("whitegrid")


class StatisticalValidationConfig:
    """
    Configuration class for statistical validation parameters.

    Attributes:
        offset_points (int): Number of points to offset predictions for alignment
        significance_level (float): Statistical significance threshold (alpha)
        output_directory (str): Directory to save results and visualizations
        years (List[str]): Years to analyze
    """

    def __init__(self,
                 offset_points: int = 36,
                 significance_level: float = 0.05,
                 output_directory: str = 'statistical_results',
                 years: List[str] = None):
        """
        Initialize statistical validation configuration.

        Args:
            offset_points: Number of initial points to offset in predictions
            significance_level: Alpha level for statistical tests
            output_directory: Output directory for results
            years: List of years to analyze (default: ['2019', '2021', '2023'])
        """
        self.offset_points = offset_points
        self.significance_level = significance_level
        self.output_directory = output_directory
        self.years = years or ['2019', '2021', '2023']


class StatisticalValidationRunner:
    """
    Main class for running statistical validation of model predictions.

    This class handles the complete workflow of loading prediction data,
    performing statistical comparisons, and generating reports.
    """

    def __init__(self, config: StatisticalValidationConfig):
        """
        Initialize the statistical validation runner.

        Args:
            config: Configuration object with validation parameters
        """
        self.config = config
        self.all_data = {}
        self.analysis_results = {}

    def load_all_predictions(self) -> Optional[Dict[str, Dict[str, Any]]]:
        """
        Load all prediction files from the data directory.

        Returns:
            Dictionary containing loaded data for each year/mode combination,
            or None if no files are found
        """
        all_data = {}

        # Load main dataset to get real values
        try:
            dataset = pd.read_csv('./datasets/data_total.csv')
            dataset['value'] = dataset['value'].replace(0, np.nan)
            dataset['value'] = dataset['value'].interpolate(method='linear')
            timestamps_main = dataset['datetime']
            demand_main = dataset['value']
        except FileNotFoundError:
            print("ERROR: datasets/data_total.csv not found!")
            return None

        # Find all optuna prediction files
        pattern = "data/*_optuna/predictions_gpu_ALL_MODELS_*.csv"
        files = glob.glob(pattern)

        if not files:
            print("ERROR: No prediction files found!")
            return None

        for filepath in sorted(files):
            # Extract year and mode from filename
            filename = os.path.basename(filepath)
            parts = filename.replace('predictions_gpu_ALL_MODELS_', '').replace('.csv', '')

            # Determine year and mode
            if '_full' in parts:
                year = parts.replace('_full', '')
                mode = 'FULL'
                mode_folder = 'full'
            else:
                year = parts
                mode = 'BASIC'
                mode_folder = 'basic'

            # Load optuna data
            df_optuna = pd.read_csv(filepath)

            # Get real values from main dataset for this year
            train_end_target = f'{int(year)-1}-12-31 23:00:00'
            test_end_target = f'{year}-12-31 23:00:00'

            train_end_idx = None
            test_end_idx = None

            for idx, timestamp in enumerate(timestamps_main):
                if str(timestamp) == train_end_target:
                    train_end_idx = idx
                if str(timestamp) == test_end_target:
                    test_end_idx = idx

            if train_end_idx is None or test_end_idx is None:
                continue

            # Extract real values for test period
            test_demand = demand_main[train_end_idx:test_end_idx].values

            # Replace optuna 'real' with data_total real values
            df_optuna['real'] = test_demand[:len(df_optuna)]

            # For 2021, load ONLY LSTM from non-optuna folder
            lstm_source = "optuna"

            if year == "2021":
                # Load LSTM only
                lstm_file = f"data/{year}/{mode_folder}/predictions_lstm_{mode_folder}_{year}.csv"
                if os.path.exists(lstm_file):
                    df_lstm = pd.read_csv(lstm_file)
                    if 'value' in df_lstm.columns:
                        # LSTM files don't have the initial NaN values
                        # Need to pad them with offset NaN values to match structure
                        padding = np.full(self.config.offset_points, np.nan)
                        lstm_values = np.concatenate([padding, df_lstm['value'].values])
                        df_optuna['pred_lstm'] = lstm_values[:len(df_optuna)]
                        lstm_source = "non-optuna (LSTM only)"

            # Get model columns
            model_cols = [col for col in df_optuna.columns if 'pred_' in col.lower()]

            key = f"{year}_{mode}"
            all_data[key] = {
                'df': df_optuna,
                'year': year,
                'mode': mode,
                'models': model_cols,
                'filepath': filepath,
                'lstm_source': lstm_source,
                'offset_applied': self.config.offset_points
            }

        self.all_data = all_data
        return all_data

    @staticmethod
    def calculate_metrics(real: np.ndarray,
                         pred: np.ndarray,
                         offset: int = 36) -> Optional[Dict[str, Any]]:
        """
        Calculate error metrics with offset correction and NaN handling.

        Args:
            real: Array of real values
            pred: Array of predicted values
            offset: Number of initial points to skip

        Returns:
            Dictionary with MAE, RMSE, MAPE, and error arrays, or None if invalid
        """
        # Apply offset to both real and pred
        real = real[offset:]
        pred = pred[offset:]

        mask = ~(np.isnan(real) | np.isnan(pred))
        real_clean = real[mask]
        pred_clean = pred[mask]

        if len(real_clean) == 0:
            return None

        errors = pred_clean - real_clean
        mae = np.mean(np.abs(errors))
        rmse = np.sqrt(np.mean(errors**2))
        mape = np.mean(np.abs(errors / real_clean) * 100)

        return {
            'mae': mae,
            'rmse': rmse,
            'mape': mape,
            'n': len(real_clean),
            'errors': errors
        }

    @staticmethod
    def statistical_test(errors1: np.ndarray,
                        errors2: np.ndarray) -> Tuple[Optional[float], Optional[float]]:
        """
        Perform Wilcoxon signed-rank and paired t-tests on absolute errors.

        Args:
            errors1: Error array from first model
            errors2: Error array from second model

        Returns:
            Tuple of (wilcoxon_p_value, ttest_p_value)
        """
        abs_errors1 = np.abs(errors1)
        abs_errors2 = np.abs(errors2)

        # Wilcoxon signed-rank test (non-parametric)
        try:
            w_stat, w_pval = stats.wilcoxon(abs_errors1, abs_errors2)
        except:
            w_pval = None

        # Paired t-test (parametric)
        try:
            t_stat, t_pval = stats.ttest_rel(abs_errors1, abs_errors2)
        except:
            t_pval = None

        return w_pval, t_pval

    @staticmethod
    def format_pvalue(p: Optional[float]) -> str:
        """
        Format p-value with significance markers.

        Args:
            p: P-value to format

        Returns:
            Formatted p-value string with significance indicators
        """
        if p is None:
            return "N/A"
        elif p < 0.001:
            return f"{p:.4f} ***"
        elif p < 0.01:
            return f"{p:.4f} **"
        elif p < 0.05:
            return f"{p:.4f} *"
        else:
            return f"{p:.4f} ns"

    def analyze_single_config(self, data_info: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Analyze models within a single year/mode configuration.

        Args:
            data_info: Dictionary containing data and metadata for the configuration

        Returns:
            Dictionary with results and comparisons, or None if analysis fails
        """
        df = data_info['df']
        year = data_info['year']
        mode = data_info['mode']

        print(f"\nAnalyzing {year} - {mode} Mode")

        # Check for real column
        if 'real' not in df.columns:
            print("ERROR: No 'real' column found!")
            return None

        real = df['real'].values

        # Calculate metrics for each model
        results = {}
        for model_col in data_info['models']:
            pred = df[model_col].values
            metrics = self.calculate_metrics(real, pred, self.config.offset_points)

            if metrics:
                model_name = model_col.replace('pred_', '').upper().replace('RANDOMFOREST', 'RF')
                results[model_name] = metrics
                print(f"  {model_name}: MAE={metrics['mae']:.2f}, RMSE={metrics['rmse']:.2f}, MAPE={metrics['mape']:.2f}%")

        if len(results) < 2:
            return {'results': results, 'comparisons': []}

        # Pairwise comparisons
        model_names = list(results.keys())
        comparisons = []

        for i, model1 in enumerate(model_names):
            for model2 in model_names[i+1:]:
                errors1 = results[model1]['errors']
                errors2 = results[model2]['errors']

                # Ensure same length
                min_len = min(len(errors1), len(errors2))
                errors1 = errors1[:min_len]
                errors2 = errors2[:min_len]

                w_pval, t_pval = self.statistical_test(errors1, errors2)

                # Determine which is better
                if results[model1]['mae'] < results[model2]['mae']:
                    better = model1
                    diff_pct = (results[model2]['mae'] - results[model1]['mae']) / results[model2]['mae'] * 100
                else:
                    better = model2
                    diff_pct = (results[model1]['mae'] - results[model2]['mae']) / results[model1]['mae'] * 100

                significant = w_pval is not None and w_pval < self.config.significance_level
                print(f"  {model1} vs {model2}: {better} better ({diff_pct:.1f}%) - p={self.format_pvalue(w_pval)}")

                comparisons.append({
                    'year': year,
                    'mode': mode,
                    'model1': model1,
                    'model2': model2,
                    'model1_mae': results[model1]['mae'],
                    'model2_mae': results[model2]['mae'],
                    'better': better,
                    'diff_pct': diff_pct,
                    'wilcoxon_p': w_pval,
                    'ttest_p': t_pval
                })

        return {'results': results, 'comparisons': comparisons}

    def compare_modes(self) -> List[Dict[str, Any]]:
        """
        Compare BASIC vs FULL modes for the same year and model.

        Returns:
            List of mode comparison results
        """
        print(f"\nMode Comparison: BASIC vs FULL")

        mode_comparisons = []

        # Group by year
        years = set(info['year'] for info in self.all_data.values())

        for year in sorted(years):
            basic_key = f"{year}_BASIC"
            full_key = f"{year}_FULL"

            if basic_key not in self.all_data or full_key not in self.all_data:
                continue

            df_basic = self.all_data[basic_key]['df']
            df_full = self.all_data[full_key]['df']
            real = df_basic['real'].values

            # Find common models
            models_basic = set(self.all_data[basic_key]['models'])
            models_full = set(self.all_data[full_key]['models'])
            common_models = models_basic & models_full

            for model_col in common_models:
                model_name = model_col.replace('pred_', '').upper().replace('RANDOMFOREST', 'RF')

                pred_basic = df_basic[model_col].values
                pred_full = df_full[model_col].values

                metrics_basic = self.calculate_metrics(real, pred_basic, self.config.offset_points)
                metrics_full = self.calculate_metrics(real, pred_full, self.config.offset_points)

                if not metrics_basic or not metrics_full:
                    continue

                # Statistical test
                min_len = min(len(metrics_basic['errors']), len(metrics_full['errors']))
                w_pval, t_pval = self.statistical_test(
                    metrics_basic['errors'][:min_len],
                    metrics_full['errors'][:min_len]
                )

                # Calculate improvement
                improvement = (metrics_basic['mae'] - metrics_full['mae']) / metrics_basic['mae'] * 100
                better_mode = "FULL" if metrics_full['mae'] < metrics_basic['mae'] else "BASIC"

                significant = w_pval is not None and w_pval < self.config.significance_level
                print(f"  {year} {model_name}: {better_mode} better ({improvement:+.1f}%) - p={self.format_pvalue(w_pval)}")

                mode_comparisons.append({
                    'year': year,
                    'model': model_name,
                    'basic_mae': metrics_basic['mae'],
                    'full_mae': metrics_full['mae'],
                    'improvement_pct': improvement,
                    'better_mode': better_mode,
                    'wilcoxon_p': w_pval
                })

        return mode_comparisons

    def create_visualizations(self, mode_comparisons: List[Dict[str, Any]]) -> None:
        """
        Create visualization plots for the analysis results.

        Args:
            mode_comparisons: Results from mode comparison analysis
        """
        os.makedirs(self.config.output_directory, exist_ok=True)

        # Collect all results for plotting
        plot_data = []
        for key, analysis in self.analysis_results.items():
            if analysis and 'results' in analysis:
                for model, metrics in analysis['results'].items():
                    year = self.all_data[key]['year']
                    mode = self.all_data[key]['mode']
                    plot_data.append({
                        'Year': year,
                        'Mode': mode,
                        'Model': model,
                        'MAE': metrics['mae'],
                        'MAPE': metrics['mape']
                    })

        df_plot = pd.DataFrame(plot_data)

        # Plot 1: MAE by Year and Mode
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        for idx, mode in enumerate(['BASIC', 'FULL']):
            df_mode = df_plot[df_plot['Mode'] == mode]
            if df_mode.empty:
                continue

            years = sorted(df_mode['Year'].unique())
            models = sorted(df_mode['Model'].unique())

            x = np.arange(len(years))
            width = 0.8 / len(models)

            for i, model in enumerate(models):
                df_model = df_mode[df_mode['Model'] == model]
                mae_values = [df_model[df_model['Year'] == year]['MAE'].values[0]
                             if len(df_model[df_model['Year'] == year]) > 0 else 0
                             for year in years]
                axes[idx].bar(x + i * width, mae_values, width, label=model, alpha=0.8)

            axes[idx].set_xlabel('Year', fontsize=12)
            axes[idx].set_ylabel('MAE', fontsize=12)
            axes[idx].set_title(f'Mean Absolute Error - {mode} Mode', fontsize=14, fontweight='bold')
            axes[idx].set_xticks(x + width * (len(models) - 1) / 2)
            axes[idx].set_xticklabels(years)
            axes[idx].legend()
            axes[idx].grid(axis='y', alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'{self.config.output_directory}/mae_comparison.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{self.config.output_directory}/mae_comparison.pdf', bbox_inches='tight')

        # Plot 2: Mode Improvement
        if mode_comparisons:
            df_mode_comp = pd.DataFrame(mode_comparisons)

            fig, ax = plt.subplots(figsize=(12, 6))

            years = sorted(df_mode_comp['year'].unique())
            models = sorted(df_mode_comp['model'].unique())

            x = np.arange(len(years))
            width = 0.8 / len(models)

            for i, model in enumerate(models):
                df_model = df_mode_comp[df_mode_comp['model'] == model]
                improvements = [df_model[df_model['year'] == year]['improvement_pct'].values[0]
                               if len(df_model[df_model['year'] == year]) > 0 else 0
                               for year in years]

                colors = ['green' if x > 0 else 'red' for x in improvements]
                ax.bar(x + i * width, improvements, width, label=model, alpha=0.8)

            ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
            ax.set_xlabel('Year', fontsize=12)
            ax.set_ylabel('Improvement (%)', fontsize=12)
            ax.set_title('FULL vs BASIC Mode: Performance Change\n(Positive = FULL is better)',
                        fontsize=14, fontweight='bold')
            ax.set_xticks(x + width * (len(models) - 1) / 2)
            ax.set_xticklabels(years)
            ax.legend()
            ax.grid(axis='y', alpha=0.3)

            plt.tight_layout()
            plt.savefig(f'{self.config.output_directory}/mode_improvement.png', dpi=300, bbox_inches='tight')
            plt.savefig(f'{self.config.output_directory}/mode_improvement.pdf', bbox_inches='tight')

    def save_summary(self, mode_comparisons: List[Dict[str, Any]]) -> None:
        """
        Save summary reports to files.

        Args:
            mode_comparisons: Results from mode comparison analysis
        """
        os.makedirs(self.config.output_directory, exist_ok=True)

        # Summary text file
        with open(f'{self.config.output_directory}/SUMMARY.txt', 'w') as f:
            f.write("="*80 + "\n")
            f.write("STATISTICAL VALIDATION SUMMARY\n")
            f.write("="*80 + "\n\n")
            f.write("Significance levels:\n")
            f.write("  *** p < 0.001 (highly significant)\n")
            f.write("  **  p < 0.01  (very significant)\n")
            f.write("  *   p < 0.05  (significant)\n")
            f.write("  ns           (not significant)\n\n")

            f.write("="*80 + "\n")
            f.write("MODEL COMPARISONS\n")
            f.write("="*80 + "\n\n")

            for key, analysis in self.analysis_results.items():
                if not analysis or 'comparisons' not in analysis:
                    continue

                year = self.all_data[key]['year']
                mode = self.all_data[key]['mode']

                f.write(f"\n{year} - {mode} Mode\n")
                f.write("-"*40 + "\n")

                for comp in analysis['comparisons']:
                    f.write(f"\n{comp['model1']} vs {comp['model2']}:\n")
                    f.write(f"  MAE: {comp['model1_mae']:.2f} vs {comp['model2_mae']:.2f} ")
                    f.write(f"({comp['diff_pct']:.1f}% diff)\n")
                    f.write(f"  Wilcoxon: {self.format_pvalue(comp['wilcoxon_p'])}\n")
                    f.write(f"  Winner: {comp['better']}\n")

            if mode_comparisons:
                f.write("\n" + "="*80 + "\n")
                f.write("MODE COMPARISONS (BASIC vs FULL)\n")
                f.write("="*80 + "\n\n")

                for comp in mode_comparisons:
                    f.write(f"\n{comp['year']} - {comp['model']}:\n")
                    f.write(f"  BASIC MAE: {comp['basic_mae']:.2f}\n")
                    f.write(f"  FULL MAE:  {comp['full_mae']:.2f}\n")
                    f.write(f"  Change: {comp['improvement_pct']:+.1f}%\n")
                    f.write(f"  Wilcoxon: {self.format_pvalue(comp['wilcoxon_p'])}\n")
                    f.write(f"  Winner: {comp['better_mode']}\n")

        # CSV with all comparisons
        all_comps = []
        for key, analysis in self.analysis_results.items():
            if analysis and 'comparisons' in analysis:
                all_comps.extend(analysis['comparisons'])

        if all_comps:
            pd.DataFrame(all_comps).to_csv(f'{self.config.output_directory}/model_comparisons.csv', index=False)

        if mode_comparisons:
            pd.DataFrame(mode_comparisons).to_csv(f'{self.config.output_directory}/mode_comparisons.csv', index=False)

    def run_validation(self) -> Dict[str, Any]:
        """
        Run the complete statistical validation workflow.

        Returns:
            Dictionary containing all analysis results and metadata
        """
        print("Starting Statistical Validation")

        # Load all data automatically
        self.all_data = self.load_all_predictions()

        if not self.all_data:
            print("ERROR: No data found!")
            return {"error": "No data found"}

        # Analyze each configuration
        self.analysis_results = {}
        for key, data_info in self.all_data.items():
            self.analysis_results[key] = self.analyze_single_config(data_info)

        # Compare modes
        mode_comparisons = self.compare_modes()

        # Generate visualizations
        self.create_visualizations(mode_comparisons)

        # Save reports
        self.save_summary(mode_comparisons)

        print(f"Analysis complete. Results saved to {self.config.output_directory}/")

        return {
            "analysis_results": self.analysis_results,
            "mode_comparisons": mode_comparisons,
            "config": self.config.__dict__,
            "data_info": {k: {k2: v2 for k2, v2 in v.items() if k2 != 'df'}
                         for k, v in self.all_data.items()}
        }
def main():
    """Main execution function."""
    config = StatisticalValidationConfig()
    validator = StatisticalValidationRunner(config)
    results = validator.run_validation()

    return results


if __name__ == "__main__":
    main()
