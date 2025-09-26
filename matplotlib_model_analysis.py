"""
Matplotlib visualization script for machine learning model analysis.

This script creates comprehensive visualizations and performance analysis
for energy demand forecasting models (Random Forest, MLP, LSTM) using
Matplotlib with advanced zoom functionalities.
"""

import json
import os
import sys
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Import custom chart generator
from utils.matplotlib_charts import MatplotlibChartGenerator
from sklearn import metrics


class AnalysisConfig:
    """Configuration settings for model analysis and visualization."""

    def __init__(self, year: int = 2021, mode: str = "basic", use_optuna: bool = True):
        self.year = year
        self.mode = mode.lower()
        self.use_optuna = use_optuna
        self.offset_initial = 36

        self.chart_colors = [
            "#1f77b4",
            "#ff7f0e",
            "#2ca02c",
            "#d62728",
            "#e377c2",
            "#8c564b",
            "#bcbd22",
            "#9B9B9B",
            "#1F1F1F",
            "#9E5A5A",
        ]

        # Model configuration
        if not self.use_optuna:
            self.model_config = {
                "RF": f"./data/{self.year}/{self.mode}/predictions_rf_{self.mode}_{self.year}.csv",
                "MLP": f"./data/{self.year}/{self.mode}/predictions_perceptron_{self.mode}_{self.year}.csv",
                "LSTM": f"./data/{self.year}/{self.mode}/predictions_lstm_{self.mode}_{self.year}.csv",
            }
        else:
            suffix = "_full" if self.mode == "full" else ""
            self.optuna_file = f"./data/{self.year}_optuna/predictions_gpu_ALL_MODELS_{self.year}{suffix}.csv"


class DataLoader:
    """Handles loading and preprocessing of main dataset and predictions."""

    def __init__(self, config: AnalysisConfig):
        self.config = config

    def load_main_dataset(self) -> Optional[pd.DataFrame]:
        """Load the main energy demand dataset."""
        path = "./datasets/data_total.csv"

        dataset = pd.read_csv(path)
        print(f"Main dataset loaded from: {path}")

        dataset["value"] = dataset["value"].replace(0, np.nan)
        dataset["value"] = dataset["value"].interpolate(method="linear")

        print(f"Dataset: {len(dataset):,} records")
        return dataset

    def find_temporal_periods(self, dataset: pd.DataFrame) -> Dict[str, Optional[int]]:
        """Find training and test period indices in the dataset."""
        timestamps = (
            dataset["datetime"]
            if "datetime" in dataset.columns
            else dataset.get("timestamp")
        )

        indices = {"train_start": None, "train_end": None, "test_end": None}

        targets = {
            "train_start": f"{self.config.year-3}-01-01 00:00:00",
            "train_end": f"{self.config.year-1}-12-31 23:00:00",
            "test_end": f"{self.config.year}-12-31 23:00:00",
        }

        for key, target_time in targets.items():
            for idx, timestamp in enumerate(timestamps):
                if str(timestamp) == target_time:
                    indices[key] = idx
                    break

        return indices

    def load_model_predictions(
        self,
    ) -> Tuple[Dict[str, np.ndarray], List[str], List[str]]:
        """Load predictions from all available models."""
        predictions = {}
        loaded_files = []
        missing_files = []

        predictions_dir = (
            f"{self.config.year}_optuna"
            if self.config.use_optuna
            else f"{self.config.year}/{self.config.mode}"
        )

        if not self.config.use_optuna:

            for model_name, filename in self.config.model_config.items():
                file_path = os.path.join(predictions_dir, filename)

                try:
                    pred_data = pd.read_csv(file_path, dtype=float)[
                        "value"
                    ].values.flatten()

                    if model_name == "LSTM":
                        padding = np.full(36, np.nan)
                        pred_data = np.concatenate([padding, pred_data])
                        print(
                            f"{model_name}: {len(pred_data):,} predictions (with 36h correction)"
                        )
                    else:
                        print(f"{model_name}: {len(pred_data):,} predictions loaded")

                    predictions[model_name] = pred_data
                    loaded_files.append(f"{model_name}: {filename}")

                except FileNotFoundError:
                    missing_files.append(f"{model_name}: {filename}")
                    print(f"File not found: {filename}")

                except Exception as e:
                    missing_files.append(f"{model_name}: {filename} (error: {str(e)})")
                    print(f"Error loading {filename}: {str(e)}")
        else:
            # For Optuna, use the full path directly
            optuna_path = self.config.optuna_file

            try:
                df_optuna = pd.read_csv(optuna_path)

                col_map = {
                    "RF": "pred_randomforest",
                    "MLP": "pred_mlp",
                    "LSTM": "pred_lstm",
                }

                offsets = {}
                valid_models = []

                for model_name, column in col_map.items():
                    if column not in df_optuna.columns:
                        print(
                            f"Warning: Column '{column}' missing for model {model_name}"
                        )
                        continue

                    series = pd.to_numeric(df_optuna[column], errors="coerce").to_numpy(
                        dtype=float
                    )

                    if np.all(np.isnan(series)):
                        print(f"Warning: Column '{column}' contains only NaN values")
                        continue

                    mask_valid = ~np.isnan(series)
                    first_valid = int(np.argmax(mask_valid)) if mask_valid.any() else 0

                    predictions[model_name] = series
                    offsets[model_name] = first_valid
                    valid_models.append(model_name)
                    loaded_files.append(
                        f"{model_name}: {self.config.optuna_file} (Optuna)"
                    )

                    print(
                        f"{model_name}: {len(series):,} predictions (Optuna), offset = {first_valid}"
                    )

                if valid_models:

                    self.config.offset_initial = max(offsets.values())
                    print(f"Dynamic offset set to: {self.config.offset_initial}")

            except FileNotFoundError:
                missing_files.append(f"Optuna: {self.config.optuna_file}")
                print(f"Optuna file not found: {self.config.optuna_file}")

            except Exception as e:
                missing_files.append(
                    f"Optuna: {self.config.optuna_file} (error: {str(e)})"
                )
                print(f"Error loading Optuna file: {str(e)}")

        return predictions, loaded_files, missing_files


class MetricsCalculator:
    """Calculates performance metrics for model evaluation."""

    @staticmethod
    def calculate_mape(actual: np.ndarray, predicted: np.ndarray) -> float:
        """Calculate Mean Absolute Percentage Error."""
        actual, predicted = np.array(actual), np.array(predicted)

        if np.any(actual == 0):
            actual = np.where(actual == 0, np.nan, actual)
            actual = pd.Series(actual).interpolate(method="linear").to_numpy()

        return np.mean(np.abs((actual - predicted) / actual)) * 100

    @staticmethod
    def calculate_mae(actual: np.ndarray, predicted: np.ndarray) -> float:
        """Calculate Mean Absolute Error."""
        return np.mean(np.abs(actual - predicted))

    @staticmethod
    def calculate_rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
        """Calculate Root Mean Square Error."""
        mse = np.mean((actual - predicted) ** 2)
        return np.sqrt(mse)

    @staticmethod
    def calculate_nrmse(actual: np.ndarray, predicted: np.ndarray) -> float:
        """Calculate Normalized Root Mean Square Error."""
        rmse = np.sqrt(np.mean((actual - predicted) ** 2))
        return (rmse / np.mean(actual)) * 100


class ChartGenerator:
    """Generates matplotlib charts for model analysis."""

    def __init__(self, config: AnalysisConfig):
        self.config = config

        self.matplotlib_generator = MatplotlibChartGenerator(
            nome_arquivo=f"analysis_{config.year}_{config.mode}",
            cores=config.chart_colors,
            salvar_resultados=True,
            pasta_saida="charts_matplotlib",
        )

    def calculate_zoom_window(
        self, timestamps: pd.Series, train_end_idx: int, test_size: int
    ) -> Tuple[Optional[int], Optional[int]]:
        """Calculate zoom window for June period."""
        june_start_target = f"{self.config.year}-06-01 00:00:00"
        june_end_target = f"{self.config.year}-06-30 23:00:00"

        try:

            june_start_indices = np.where(timestamps == june_start_target)[0]
            june_end_indices = np.where(timestamps == june_end_target)[0]

            if len(june_start_indices) > 0:
                june_start_abs = int(june_start_indices[0])
                test_start_abs = train_end_idx + 1

                zoom_start_rel = max(
                    0, (june_start_abs - test_start_abs) - self.config.offset_initial
                )

                if len(june_end_indices) > 0:
                    june_end_abs = int(june_end_indices[0])
                    zoom_end_rel = (
                        max(
                            0,
                            (june_end_abs - test_start_abs)
                            - self.config.offset_initial,
                        )
                        + 1
                    )
                else:
                    zoom_end_rel = zoom_start_rel + (30 * 24)

                print(f"Zoom window (June): [{zoom_start_rel}, {zoom_end_rel})")
                return zoom_start_rel, min(zoom_end_rel, test_size)

        except Exception as e:
            print(f"Warning: Could not calculate June zoom window ({e})")

        return None, None

    def create_real_demand_chart(
        self, timestamps: pd.Series, demand: pd.Series, train_end_idx: int
    ) -> None:
        """Create chart showing real energy demand."""
        if self.matplotlib_generator is None:
            return

        start_vis = train_end_idx + 1
        end_vis = start_vis + 8760

        x_data = list(range(len(timestamps[start_vis:end_vis])))
        y_data = list(demand[start_vis:end_vis])

        self.matplotlib_generator.grafico_linha(
            x=x_data,
            y=y_data,
            nome_eixo_x="Time (h)",
            nome_eixo_y="Demand (MW)",
            titulo="Real Electrical Energy Demand",
            nome_legenda="Real Demand",
            salvar_como="real_demand",
            figsize=(12, 8),
        )

        print(
            f"Real demand chart created for period: {timestamps.iloc[start_vis]} to {timestamps.iloc[end_vis-1]}"
        )

    def create_comparative_chart(
        self,
        predictions: Dict[str, np.ndarray],
        test_demand: np.ndarray,
        zoom_window: Tuple[Optional[int], Optional[int]],
    ) -> None:
        """Create comparative chart with all models."""
        if self.matplotlib_generator is None:
            return

        adjusted_demand = test_demand[self.config.offset_initial :]

        min_size = len(adjusted_demand)
        for model_name, preds in predictions.items():
            available_size = len(preds[self.config.offset_initial :])
            min_size = min(min_size, available_size)

        x_data = list(range(min_size))
        series_data = [list(adjusted_demand[:min_size])]
        series_labels = ["Real Demand"]
        dashed_lines = []

        line_counter = 2
        for model_name, preds in predictions.items():
            model_series = preds[
                self.config.offset_initial : self.config.offset_initial + min_size
            ]
            series_data.append(list(model_series))
            series_labels.append(model_name)
            dashed_lines.append(line_counter)
            line_counter += 1

        zoom_start, zoom_end = zoom_window
        if zoom_start is not None and zoom_end is not None and zoom_start < min_size:
            zoom_xlim = (max(0, zoom_start), min(min_size, zoom_end))
        else:
            zoom_xlim = (
                int(min_size * 0.4),
                int(min_size * 0.6),
            )

        self.matplotlib_generator.grafico_com_zoom(
            x=x_data,
            y=series_data,
            nome_eixo_x="Time (h)",
            nome_eixo_y="Demand (MW)",
            titulo="",
            nome_legenda=series_labels,
            linha_tracejada=dashed_lines,
            zoom_xlim=zoom_xlim,
            salvar_como=f"comparative_models_{self.config.year}_{self.config.mode}",
            figsize=(12, 8),
        )

        print(f"Comparative chart created with {len(predictions)} models")

    def create_individual_charts(
        self,
        predictions: Dict[str, np.ndarray],
        test_demand: np.ndarray,
        zoom_window: Tuple[Optional[int], Optional[int]],
    ) -> None:
        """Create individual charts for each model."""
        if self.matplotlib_generator is None:
            return

        adjusted_demand = test_demand[self.config.offset_initial :]

        for i, (model_name, preds) in enumerate(predictions.items(), 1):
            print(f"Creating individual chart {i}/{len(predictions)}: {model_name}")

            chart_size = min(
                len(adjusted_demand), len(preds[self.config.offset_initial :])
            )
            real_data = list(adjusted_demand[:chart_size])
            pred_data = list(
                preds[
                    self.config.offset_initial : self.config.offset_initial + chart_size
                ]
            )
            x_data = list(range(chart_size))

            zoom_start, zoom_end = zoom_window
            if (
                zoom_start is not None
                and zoom_end is not None
                and zoom_start < chart_size
            ):
                zoom_xlim = (max(0, zoom_start), min(chart_size, zoom_end))
            else:
                zoom_xlim = (int(chart_size * 0.4), int(chart_size * 0.6))

            self.matplotlib_generator.grafico_com_zoom(
                x=x_data,
                y=[real_data, pred_data],
                nome_eixo_x="Time (h)",
                nome_eixo_y="Demand (MW)",
                titulo="",
                nome_legenda=["Real Demand", model_name],
                linha_tracejada=[2],
                zoom_xlim=zoom_xlim,
                salvar_como=f"{model_name.lower()}_{self.config.year}_{self.config.mode}",
                figsize=(12, 8),
            )

        print(f"All {len(predictions)} individual charts created")


class ModelAnalyzer:
    """Main class for comprehensive model analysis and visualization."""

    def __init__(self, year: int = 2021, mode: str = "basic", use_optuna: bool = True):
        self.config = AnalysisConfig(year, mode, use_optuna)
        self.data_loader = DataLoader(self.config)
        self.metrics_calc = MetricsCalculator()
        self.chart_gen = ChartGenerator(self.config)

        warnings.filterwarnings("ignore")

    def run_complete_analysis(self) -> Dict:
        """Run complete analysis including data loading, visualization, and metrics."""
        print(
            f"Configuration: Year {self.config.year}, Mode {self.config.mode.upper()}, Optuna {self.config.use_optuna}"
        )

        print("\nLoading main dataset...")
        dataset = self.data_loader.load_main_dataset()
        if dataset is None:
            return {}

        print("Finding temporal periods...")
        periods = self.data_loader.find_temporal_periods(dataset)

        if not all(periods.values()):
            print(f"Error: Could not find temporal periods for year {self.config.year}")
            return {}

        timestamps = (
            dataset["datetime"]
            if "datetime" in dataset.columns
            else dataset.get("timestamp")
        )
        demand = dataset["value"]

        print(
            f"Training period: {timestamps.iloc[periods['train_start']]} to {timestamps.iloc[periods['train_end']]}"
        )
        print(
            f"Test period: {timestamps.iloc[periods['train_end']+1]} to {timestamps.iloc[periods['test_end']-1]}"
        )

        test_demand = demand[periods["train_end"] : periods["test_end"]]

        print("\nLoading model predictions...")
        predictions, loaded_files, missing_files = (
            self.data_loader.load_model_predictions()
        )

        print(f"\nLoading summary:")
        print(f"Loaded: {len(loaded_files)} files")
        print(f"Missing: {len(missing_files)} files")

        if not predictions:
            print("No predictions loaded. Analysis cannot continue.")
            return {}

        zoom_window = self.chart_gen.calculate_zoom_window(
            timestamps, periods["train_end"], len(test_demand)
        )

        if MatplotlibChartGenerator is not None:
            print("\nGenerating visualizations...")

            self.chart_gen.create_real_demand_chart(
                timestamps, demand, periods["train_end"]
            )

            self.chart_gen.create_comparative_chart(
                predictions, test_demand, zoom_window
            )

            self.chart_gen.create_individual_charts(
                predictions, test_demand, zoom_window
            )

        print("\nCalculating performance metrics...")
        results = self._calculate_metrics(predictions, test_demand)

        self._export_results(results, loaded_files, missing_files)

        return {
            "predictions": predictions,
            "metrics": results,
            "config": self.config.__dict__,
        }

    def _calculate_metrics(
        self, predictions: Dict[str, np.ndarray], test_demand: np.ndarray
    ) -> List[Dict]:
        """Calculate performance metrics for all models."""
        print(f"\n{'='*60}")
        print(f"PERFORMANCE METRICS - {self.config.year} ({self.config.mode.upper()})")
        print(f"{'='*60}")

        results = []

        for model_name, model_preds in predictions.items():
            print(f"\n{model_name}")
            print("-" * 20)

            adjusted_demand = test_demand[self.config.offset_initial :]

            comparison_size = min(
                len(adjusted_demand), len(model_preds[self.config.offset_initial :])
            )
            real_values = np.array(adjusted_demand[:comparison_size], dtype=float)
            pred_values = np.array(
                model_preds[
                    self.config.offset_initial : self.config.offset_initial
                    + comparison_size
                ],
                dtype=float,
            )

            valid_mask = (~np.isnan(real_values)) & (~np.isnan(pred_values))
            real_values = real_values[valid_mask]
            pred_values = pred_values[valid_mask]

            print(f"Points analyzed: {len(real_values):,}")

            if len(real_values) < 2:
                print("Insufficient valid points; skipping metrics for this model.")
                continue

            mape_result = self.metrics_calc.calculate_mape(real_values, pred_values)
            mae_result = self.metrics_calc.calculate_mae(real_values, pred_values)
            rmse_result = self.metrics_calc.calculate_rmse(real_values, pred_values)
            nrmse_result = self.metrics_calc.calculate_nrmse(real_values, pred_values)
            r2_result = metrics.r2_score(real_values, pred_values)

            print(f"MAPE: {mape_result:.2f}%")
            print(f"MAE: {mae_result:.2f}")
            print(f"RMSE: {rmse_result:.2f}")
            print(f"NRMSE: {nrmse_result:.2f}%")
            print(f"R²: {r2_result:.4f}")

            results.append(
                {
                    "Model": model_name,
                    "MAPE (%)": f"{mape_result:.2f}",
                    "MAE": f"{mae_result:.2f}",
                    "RMSE": f"{rmse_result:.2f}",
                    "NRMSE (%)": f"{nrmse_result:.2f}",
                    "R²": f"{r2_result:.4f}",
                }
            )

        if results:
            print(f"\n{'='*60}")
            print("CONSOLIDATED METRICS SUMMARY")
            print(f"{'='*60}")

            metrics_df = pd.DataFrame(results)
            print(metrics_df.to_string(index=False))

        return results

    def _export_results(
        self, results: List[Dict], loaded_files: List[str], missing_files: List[str]
    ) -> None:
        """Export metrics results to CSV and summary files."""
        if not results:
            return

        print(f"\n{'='*60}")
        print("EXPORTING METRICS TO CSV")
        print(f"{'='*60}")

        output_dir = "metrics_results"
        os.makedirs(output_dir, exist_ok=True)

        csv_filename = f"metrics_{self.config.year}_{self.config.mode}"
        if self.config.use_optuna:
            csv_filename += "_optuna"
        csv_filename += ".csv"
        csv_path = os.path.join(output_dir, csv_filename)

        try:
            metrics_df = pd.DataFrame(results)
            metrics_df.to_csv(csv_path, index=False, encoding="utf-8")
            print(f"Metrics exported to: {csv_path}")

            summary_filename = f"metrics_summary_{self.config.year}_{self.config.mode}"
            if self.config.use_optuna:
                summary_filename += "_optuna"
            summary_filename += ".txt"
            summary_path = os.path.join(output_dir, summary_filename)

            with open(summary_path, "w", encoding="utf-8") as f:
                f.write("PERFORMANCE METRICS SUMMARY\n")
                f.write("=" * 50 + "\n\n")
                f.write("Configuration:\n")
                f.write(f"- Analysis Year: {self.config.year}\n")
                f.write(f"- Mode: {self.config.mode.upper()}\n")
                f.write(f"- Optuna: {self.config.use_optuna}\n")
                f.write(f"- Models analyzed: {len(results)}\n")
                f.write(f"- Offset applied: {self.config.offset_initial}\n\n")

                f.write("Files loaded:\n")
                for file in loaded_files:
                    f.write(f"- {file}\n")

                if missing_files:
                    f.write("\nFiles missing:\n")
                    for file in missing_files:
                        f.write(f"- {file}\n")

                f.write("\nMetrics calculated:\n")
                f.write("- MAPE: Mean Absolute Percentage Error (%)\n")
                f.write("- MAE: Mean Absolute Error\n")
                f.write("- RMSE: Root Mean Square Error\n")
                f.write("- NRMSE: Normalized Root Mean Square Error (%)\n")
                f.write("- R²: Coefficient of Determination\n")

            print(f"Summary exported to: {summary_path}")

        except Exception as e:
            print(f"Error exporting results: {str(e)}")


def main():
    """Main execution function."""

    YEAR = 2019
    MODE = "basic"  # Options: "basic", "full"
    USE_OPTUNA = True

    print(f"Starting analysis: Year {YEAR}, Mode {MODE}, Optuna {USE_OPTUNA}")

    analyzer = ModelAnalyzer(year=YEAR, mode=MODE, use_optuna=USE_OPTUNA)
    results = analyzer.run_complete_analysis()

    if results:
        print("\nAnalysis completed successfully!")
        print("Generated outputs:")
        print("- Performance metrics (CSV and summary)")
        if MatplotlibChartGenerator is not None:
            print("- Matplotlib charts (PDF format)")
        else:
            print("- Charts not generated (matplotlib_charts not available)")
    else:
        print("Analysis failed. Check data availability and configuration.")


if __name__ == "__main__":
    main()
