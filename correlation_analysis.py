"""
Correlation analysis script for feature selection across multiple years.

This script performs correlation analysis on energy demand forecasting datasets
to identify and select the most relevant features across different years (2019, 2021, 2023).
It removes features with low correlation to the target and high inter-correlation.
"""

import os
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd


class CorrelationConfig:
    """Configuration settings for correlation analysis."""

    def __init__(
        self,
        threshold_low_corr: float = 0.2,
        threshold_high_corr: float = 0.9,
        years: List[int] = None,
    ):
        self.threshold_low_corr = threshold_low_corr
        self.threshold_high_corr = threshold_high_corr
        self.years = years or [2019, 2021, 2023]
        self.target_column = "value"
        self.output_dir = "correlation_results"

        self.calendar_substrings = [
            "year",
            "month",
            "day",
            "hour",
            "day_of_week",
            "day_of_year",
            "week_of_year",
            "is_weekend",
            "datetime",
            "season",
            "hour_of_day",
            "month_of_year",
            "day_of_week_avg",
        ]


class DataProcessor:
    """Handles data loading and preprocessing for correlation analysis."""

    def __init__(self, config: CorrelationConfig):
        self.config = config

    def load_and_filter_data(self, year: int) -> Tuple[pd.DataFrame, pd.Series]:
        """Load and filter dataset for a specific year."""
        df = pd.read_csv("datasets/data_total.csv")
        df = df[df["year"] == year].reset_index(drop=True)

        if self.config.target_column not in df.columns:
            raise ValueError(
                f"Target column '{self.config.target_column}' not found in dataset for {year}"
            )

        target = df[self.config.target_column]
        features = self._select_numeric_features(df)

        return features, target

    def _select_numeric_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Select relevant numeric features, excluding calendar and derived columns."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        cols_to_exclude = [
            col
            for col in numeric_cols
            if any(substr in col for substr in ["sin", "cos", "lag", "rolling"])
            or any(cs == col or cs in col for cs in self.config.calendar_substrings)
        ]

        numeric_cols = [col for col in numeric_cols if col not in cols_to_exclude]

        if self.config.target_column in numeric_cols:
            numeric_cols.remove(self.config.target_column)

        return df[numeric_cols]

    def remove_zero_variance_features(self, features: pd.DataFrame) -> pd.DataFrame:
        """Remove features with zero variance."""
        features_std = features.std()
        zero_var_cols = features_std[features_std == 0].index.tolist()

        if zero_var_cols:
            print(f"Removing {len(zero_var_cols)} features with zero variance")
            features = features.drop(columns=zero_var_cols)

        return features

    def handle_missing_values(
        self, features: pd.DataFrame, target: pd.Series
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Handle missing values by filling with mean."""
        features_filled = features.fillna(features.mean())
        target_filled = target.fillna(target.mean())
        return features_filled, target_filled


class CorrelationAnalyzer:
    """Performs correlation analysis and feature selection."""

    def __init__(self, config: CorrelationConfig):
        self.config = config

    def calculate_target_correlations(
        self, features: pd.DataFrame, target: pd.Series
    ) -> pd.Series:
        """Calculate correlations between features and target variable."""
        correlations = features.corrwith(target)
        valid_correlations = correlations.dropna()

        print(
            f"Valid correlations calculated: {len(valid_correlations)} of {len(correlations)}"
        )

        if len(valid_correlations) == 0:
            raise ValueError("No valid correlations found")

        return valid_correlations

    def filter_low_correlation_features(
        self, features: pd.DataFrame, correlations: pd.Series
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Remove features with low correlation to target."""
        low_corr_features = correlations[
            abs(correlations) < self.config.threshold_low_corr
        ].index.tolist()

        print(
            f"Features removed due to low correlation (< {self.config.threshold_low_corr}): {len(low_corr_features)}"
        )

        filtered_features = features.drop(columns=low_corr_features)
        filtered_correlations = correlations.drop(low_corr_features)

        return filtered_features, filtered_correlations

    def remove_high_intercorrelation_features(
        self, features: pd.DataFrame, correlations: pd.Series
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Remove features with high inter-correlation."""
        corr_matrix = features.corr().abs()
        upper_tri = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )

        high_corr_pairs = self._find_high_correlation_pairs(corr_matrix)
        print(f"Pairs with correlation > 0.95: {len(high_corr_pairs)}")

        high_corr_features = [
            column
            for column in upper_tri.columns
            if any(upper_tri[column] > self.config.threshold_high_corr)
        ]

        print(
            f"Features removed due to high inter-correlation (> {self.config.threshold_high_corr}): {len(high_corr_features)}"
        )

        final_features = features.drop(columns=high_corr_features)
        final_correlations = correlations.drop(high_corr_features)

        return final_features, final_correlations

    def _find_high_correlation_pairs(
        self, corr_matrix: pd.DataFrame
    ) -> List[Tuple[str, str, float]]:
        """Find pairs of features with high correlation."""
        high_pairs = []
        for i in range(corr_matrix.shape[0]):
            for j in range(i + 1, corr_matrix.shape[1]):
                val = corr_matrix.iat[i, j]
                if val > 0.95:
                    high_pairs.append(
                        (corr_matrix.index[i], corr_matrix.columns[j], val)
                    )
        return high_pairs

    def create_correlation_summary(self, correlations: pd.Series) -> pd.DataFrame:
        """Create a summary DataFrame with correlation information."""
        corr_df = pd.DataFrame(
            {
                "Feature": correlations.index,
                "Correlation": correlations.values,
                "Abs_Correlation": abs(correlations.values),
            }
        ).set_index("Feature")

        return corr_df.sort_values(by="Abs_Correlation", ascending=False)


class FeatureSummaryGenerator:
    """Generates summary statistics and common features across years."""

    def __init__(self, config: CorrelationConfig):
        self.config = config

    def find_common_features(self, features_by_year: Dict[int, List[str]]) -> Set[str]:
        """Find features common to all years."""
        common_features = set(features_by_year[self.config.years[0]])
        for year in self.config.years[1:]:
            common_features = common_features.intersection(set(features_by_year[year]))
        return common_features

    def get_all_unique_features(
        self, features_by_year: Dict[int, List[str]]
    ) -> Set[str]:
        """Get union of all features across years."""
        all_features = set()
        for year in self.config.years:
            all_features.update(features_by_year[year])
        return all_features

    def print_summary(
        self,
        features_by_year: Dict[int, List[str]],
        common_features: Set[str],
        all_features: Set[str],
    ):
        """Print comprehensive summary of feature selection results."""
        print(f"\n{'='*60}")
        print("FINAL SUMMARY")
        print(f"{'='*60}")

        print(f"\nFeatures per year:")
        for year in self.config.years:
            print(f"  {year}: {len(features_by_year[year])} features")

        print(f"\nCommon features across all years: {len(common_features)} features")
        print(f"Total unique features (union): {len(all_features)} features")


class ResultExporter:
    """Exports correlation analysis results to various formats."""

    def __init__(self, config: CorrelationConfig):
        self.config = config
        os.makedirs(self.config.output_dir, exist_ok=True)

    def export_yearly_correlations(self, correlations_by_year: Dict[int, pd.DataFrame]):
        """Export correlation results for each year."""
        for year in self.config.years:
            with open(
                f"{self.config.output_dir}/selected_features_corr_{year}.txt",
                "w",
                encoding="utf-8",
            ) as f:
                features_ordered = correlations_by_year[year].index.tolist()
                features_str = ", ".join(
                    [f'"{feature}"' for feature in features_ordered]
                )
                f.write(features_str)

    def export_python_variables(
        self,
        features_by_year: Dict[int, List[str]],
        correlations_by_year: Dict[int, pd.DataFrame],
        common_features: Set[str],
        all_features: Set[str],
    ):
        """Export features as Python variables."""
        with open(
            f"{self.config.output_dir}/selected_features_python.py",
            "w",
            encoding="utf-8",
        ) as f:
            f.write("# Features selected through correlation analysis\n")
            f.write("# Generated automatically based on correlation_results files\n\n")

            for year in self.config.years:
                features_list = correlations_by_year[year].index.tolist()
                features_str = str(features_list).replace("'", '"')
                f.write(f"# Features for {year} (ordered by correlation with target)\n")
                f.write(f"year_{year}_exogs_corr = {features_str}\n\n")

            for year in self.config.years:
                features_list = sorted(features_by_year[year])
                features_str = str(features_list).replace("'", '"')
                f.write(f"# Features for {year} (alphabetical order)\n")
                f.write(f"year_{year}_exogs = {features_str}\n\n")

            common_features_list = sorted(list(common_features))
            common_str = str(common_features_list).replace("'", '"')
            f.write("# Common features across all years\n")
            f.write(f"common_exogs = {common_str}\n\n")

            all_features_list = sorted(list(all_features))
            all_str = str(all_features_list).replace("'", '"')
            f.write("# Union of all features\n")
            f.write(f"all_exogs = {all_str}\n")

    def export_consolidated_correlations(
        self, correlations_by_year: Dict[int, pd.DataFrame]
    ):
        """Export consolidated correlation results for all years."""
        all_correlations = []
        for year in self.config.years:
            year_corr = correlations_by_year[year].copy()
            year_corr["Year"] = year
            year_corr["Feature_Name"] = year_corr.index
            all_correlations.append(year_corr)

        consolidated_corr = pd.concat(all_correlations, ignore_index=True)
        consolidated_corr.to_csv(
            f"{self.config.output_dir}/correlations_all_years.csv", index=False
        )

    def print_export_summary(self):
        """Print summary of exported files."""
        print(f"\nExported files:")
        print("  - selected_features_common.txt (common features across all years)")
        print("  - selected_features_all.txt (union of all features)")
        print(
            f"  - {self.config.output_dir}/correlations_all_years.csv (consolidated correlations)"
        )

        for year in self.config.years:
            print(
                f"  - {self.config.output_dir}/correlations_{year}.csv (correlations for {year})"
            )
            print(
                f"  - {self.config.output_dir}/selected_features_corr_{year}.txt (features ordered by correlation - {year})"
            )
            print(
                f"  - {self.config.output_dir}/selected_features_{year}.txt (features alphabetical order - {year})"
            )

        print(
            f"  - {self.config.output_dir}/selected_features_python.py (Python variable structure)"
        )


class CorrelationAnalysisRunner:
    """Main class that orchestrates the complete correlation analysis workflow."""

    def __init__(self, config: CorrelationConfig = None):
        self.config = config or CorrelationConfig()
        self.data_processor = DataProcessor(self.config)
        self.correlation_analyzer = CorrelationAnalyzer(self.config)
        self.summary_generator = FeatureSummaryGenerator(self.config)
        self.result_exporter = ResultExporter(self.config)

    def run_analysis(self) -> Dict:
        """Run complete correlation analysis for all configured years."""
        selected_features_by_year = {}
        correlations_by_year = {}

        for year in self.config.years:
            print(f"\n{'='*50}")
            print(f"Processing year: {year}")
            print(f"{'='*50}")

            try:
                features, target = self.data_processor.load_and_filter_data(year)
                print(f"Target shape: {target.shape}")
                print(f"Features shape: {features.shape}")
                print(f"Available records for {year}: {len(features)} records")
                print(f"Available numeric features: {len(features.columns)} features")

                features = self.data_processor.remove_zero_variance_features(features)
                features, target = self.data_processor.handle_missing_values(
                    features, target
                )

                correlations = self.correlation_analyzer.calculate_target_correlations(
                    features, target
                )

                features, correlations = (
                    self.correlation_analyzer.filter_low_correlation_features(
                        features, correlations
                    )
                )
                features, correlations = (
                    self.correlation_analyzer.remove_high_intercorrelation_features(
                        features, correlations
                    )
                )

                correlation_summary = (
                    self.correlation_analyzer.create_correlation_summary(correlations)
                )

                selected_features_by_year[year] = list(features.columns)
                correlations_by_year[year] = correlation_summary

                print(
                    f"Final selected features for {year}: {len(features.columns)} features"
                )
                print("\nTop 10 features most correlated with target:")
                print(correlation_summary.head(10))

            except Exception as e:
                print(f"Error processing year {year}: {str(e)}")
                continue

        common_features = self.summary_generator.find_common_features(
            selected_features_by_year
        )
        all_features = self.summary_generator.get_all_unique_features(
            selected_features_by_year
        )

        self.summary_generator.print_summary(
            selected_features_by_year, common_features, all_features
        )

        self.result_exporter.export_yearly_correlations(correlations_by_year)
        self.result_exporter.export_python_variables(
            selected_features_by_year,
            correlations_by_year,
            common_features,
            all_features,
        )
        self.result_exporter.export_consolidated_correlations(correlations_by_year)
        self.result_exporter.print_export_summary()

        print(f"\nProcessing completed!")

        return {
            "selected_features_by_year": selected_features_by_year,
            "correlations_by_year": correlations_by_year,
            "common_features": common_features,
            "all_features": all_features,
            "config": self.config.__dict__,
        }


def main():
    """Main execution function."""
    config = CorrelationConfig(
        threshold_low_corr=0.2, threshold_high_corr=0.9, years=[2019, 2021, 2023]
    )

    analyzer = CorrelationAnalysisRunner(config)
    results = analyzer.run_analysis()

    return results


if __name__ == "__main__":
    main()
