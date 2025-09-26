"""
Energy demand forecasting script using GPU-accelerated models.

This script trains and evaluates Random Forest, MLP, and LSTM models
using pre-optimized hyperparameters from Optuna optimization.
Supports both basic (calendar features only) and full versions.
"""

import os
import json
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import MinMaxScaler

import tensorflow as tf
from keras.api import layers, Sequential
from keras.api.optimizers import Adam
from keras.api.callbacks import EarlyStopping, ReduceLROnPlateau


class GPUConfig:
    """Configuration for GPU setup and TensorFlow optimization."""

    def __init__(self):
        self.setup_gpu()
        self.setup_warnings()

    def setup_gpu(self):
        """Configure GPU settings for optimal performance."""
        gpus = tf.config.experimental.list_physical_devices("GPU")
        if gpus:
            try:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                print(f"GPU configured: {len(gpus)} device(s)")
            except RuntimeError as e:
                print(f"GPU error: {e}")
        else:
            print("CPU will be used (no GPU available)")

    def setup_warnings(self):
        """Suppress unnecessary warnings."""
        warnings.filterwarnings("ignore")
        tf.get_logger().setLevel("ERROR")


class ParameterLoader:
    """Loads optimized parameters from Optuna results."""

    def __init__(self, base_path="datasets/optuna"):
        self.base_path = base_path

    def get_default_parameters(self):
        """Get default parameters from newMain.ipynb if Optuna results not available."""
        return {
            "mlp": {
                "n_layers": 5,
                "layer_1_size": 1024,
                "layer_2_size": 512,
                "layer_3_size": 128,
                "layer_4_size": 32,
                "layer_5_size": 8,
                "dropout": 0.2,
                "learning_rate": 0.001,
                "activation": "relu",
                "batch_size": 128,
            },
            "rf": {
                "n_estimators": 1500,
                "max_depth": 35,
                "min_samples_split": 2,
                "min_samples_leaf": 1,
                "max_features": "sqrt",
                "bootstrap": True,
            },
            "lstm": {
                "lstm_units": 200,
                "dropout": 0.2,
                "learning_rate": 0.001,
                "batch_size": 128,
                "look_back": 36,
            },
        }

    def load_optuna_params(self):
        """Load exact parameters from Optuna optimization results."""
        params = {}
        files = {
            "mlp": "optuna_mlp_results.json",
            "rf": "optuna_rf_results.json",
            "lstm": "optuna_lstm_results.json",
        }

        for model, filename in files.items():
            file_path = os.path.join(self.base_path, filename)
            try:
                with open(file_path, "r") as f:
                    data = json.load(f)
                    params[model] = data["best_params"]
                    print(
                        f"{model.upper()}: MAPE {data['best_mape']:.3f}% - Parameters loaded"
                    )

            except FileNotFoundError:
                print(f"Parameters file not found: {file_path}")
                print(
                    f"Using default parameters for {model.upper()} from newMain.ipynb"
                )
                default_params = self.get_default_parameters()
                params[model] = default_params[model]
            except Exception as e:
                print(f"Error loading {file_path}: {e}")
                print(
                    f"Using default parameters for {model.upper()} from newMain.ipynb"
                )
                default_params = self.get_default_parameters()
                params[model] = default_params[model]

        # If no Optuna files found at all, use all defaults
        if not params:
            print(
                "No Optuna optimization results found. Using all default parameters from newMain.ipynb"
            )
            params = self.get_default_parameters()

        return params


class FeatureSelector:
    """Handles feature selection based on corr results and version configuration."""

    def __init__(self):
        self.features_corr = {
            2019: [
                "temperatura_ar_c",
                "radiacao_global_kj_m2",
                "vento_velocidade_ms",
                "umidade_relativa_pct",
                "temperatura_orvalho_c",
                "pressao_atm_mb",
                "bandeira_numeric",
                "pld_mensal_reais_mwh",
            ],
            2021: ["temperatura_ar_c", "umidade_relativa_pct", "vento_velocidade_ms"],
            2023: [
                "temperatura_ar_c",
                "umidade_relativa_pct",
                "vento_velocidade_ms",
                "pressao_atm_mb",
                "pld_mensal_reais_mwh",
                "temperatura_orvalho_c",
            ],
        }

    def get_features(self, version, year, data):
        """Get feature list based on version and year."""
        if version == "basic":
            features = ["hour", "day_of_week", "month", "year", "is_weekend"]
            available_features = [
                f
                for f in ["quarter", "is_holiday", "season_numeric", "day_of_year"]
                if f in data.columns
            ]
            features.extend(available_features)

        elif version == "full":
            corr_features = self.features_corr.get(year, self.features_corr[2023])
            calendar_features = [
                "hour",
                "day_of_week",
                "month",
                "year",
                "is_weekend",
                "day_of_year",
                "week_of_year",
            ]

            for f in ["quarter", "is_holiday", "season_numeric"]:
                if f in data.columns:
                    calendar_features.append(f)

            all_features = corr_features + calendar_features
            features = [
                f
                for f in all_features
                if f in data.columns
                and data[f].dtype in ["int64", "float64", "int32", "float32"]
            ]
            features = list(dict.fromkeys(features))  # Remove duplicates

        else:
            raise ValueError("Version must be 'basic' or 'full'")

        return features


class DataLoader:
    """Handles data loading and preprocessing."""

    def __init__(self, data_path="datasets/data_total_filled.csv"):
        self.data_path = data_path

    def load_data(self):
        """Load data with support for different path configurations."""
        path = "datasets/data_total.csv"

        if os.path.exists(path):
            print(f"Loading data from: {path}")
            data = pd.read_csv(path)

        # Process data
        data["datetime"] = pd.to_datetime(data["datetime"])
        data = data.set_index("datetime")

        # Convert categorical variables
        if "season" in data.columns and data["season"].dtype == "object":
            season_map = {"Verao": 1, "Outono": 2, "Inverno": 3, "Primavera": 4}
            data["season_numeric"] = data["season"].map(season_map)

        if "bandeira_tipo" in data.columns and data["bandeira_tipo"].dtype == "object":
            bandeira_map = {
                "Verde": 1,
                "Amarela": 2,
                "Vermelha P1": 3,
                "Vermelha P2": 4,
                "Escassez Hdrica": 5,
            }
            data["bandeira_numeric"] = data["bandeira_tipo"].map(bandeira_map).fillna(0)

        # Remove lag features and string columns
        cols_to_drop = [
            col
            for col in data.columns
            if any(x in col.lower() for x in ["lag", "rolling", "sin", "cos"])
            or data[col].dtype == "object"
        ]
        data = data.drop(columns=cols_to_drop, errors="ignore")

        # Clean and set frequency
        data = data.asfreq("h").dropna()

        print(f"Dataset loaded: {data.shape[0]} records, {data.shape[1]} features")
        return data


class ModelFactory:
    """Factory class for creating and training different model types."""

    @staticmethod
    def create_keras_mlp(input_shape, params):
        """Create MLP model with Keras/TensorFlow using exact Optuna parameters."""
        model = Sequential()

        layer_1_size = params["layer_1_size"]
        activation = params["activation"]
        dropout = params["dropout"]

        model.add(
            layers.Dense(
                layer_1_size, activation=activation, input_shape=(input_shape,)
            )
        )
        model.add(layers.Dropout(dropout))

        n_layers = params["n_layers"]
        for i in range(2, n_layers + 1):
            layer_size = params[f"layer_{i}_size"]
            model.add(layers.Dense(layer_size, activation=activation))
            model.add(layers.Dropout(dropout))

        model.add(layers.Dense(1, activation="linear"))

        learning_rate = params["learning_rate"]
        model.compile(
            optimizer=Adam(learning_rate=learning_rate), loss="mse", metrics=["mae"]
        )

        return model

    @staticmethod
    def create_lstm_keras(input_shape, params):
        """Create LSTM model with Keras/TensorFlow using exact Optuna parameters."""
        model = Sequential()

        lstm_units = params["lstm_units"]
        dropout = params["dropout"]
        learning_rate = params["learning_rate"]

        model.add(layers.LSTM(lstm_units, input_shape=input_shape))
        model.add(layers.Dropout(dropout))
        model.add(layers.Dense(50, activation="relu"))
        model.add(layers.Dropout(dropout))
        model.add(layers.Dense(1, activation="linear"))

        model.compile(
            optimizer=Adam(learning_rate=learning_rate), loss="mse", metrics=["mae"]
        )

        return model

    @staticmethod
    def create_sequences(data, target, look_back):
        """Create sequences for LSTM training."""
        X, y = [], []
        for i in range(look_back, len(data)):
            X.append(data[i - look_back : i])
            y.append(target[i])
        return np.array(X), np.array(y)


class ModelTrainer:
    """Main class for training and evaluating energy forecasting models."""

    def __init__(self, version="full", year=2023):
        self.version = version
        self.year = year
        self.results = {}

        # Initialize components
        self.gpu_config = GPUConfig()
        self.param_loader = ParameterLoader()
        self.feature_selector = FeatureSelector()
        self.data_loader = DataLoader()
        self.model_factory = ModelFactory()

        print(f"TensorFlow version: {tf.__version__}")

    @staticmethod
    def mape(actual, pred):
        """Calculate Mean Absolute Percentage Error."""
        return np.mean(np.abs((actual - pred) / actual)) * 100

    def prepare_data(self):
        """Load and prepare training/test datasets."""
        data = self.data_loader.load_data()

        # Split into train/test
        train_data = data[(data["year"] < self.year) & (data["year"] > self.year - 4)]
        test_data = data[data["year"] == self.year]

        print(f"Training: {train_data.shape[0]} | Test: {test_data.shape[0]}")

        # Select features
        features = self.feature_selector.get_features(
            self.version, self.year, train_data
        )
        print(f"Selected features ({len(features)}): {features}")

        # Prepare datasets
        X_train = train_data[features]
        y_train = train_data["value"]
        X_test = test_data[features]
        y_test = test_data["value"]

        # Scale data
        X_scaler = MinMaxScaler()
        y_scaler = MinMaxScaler()

        X_train_scaled = X_scaler.fit_transform(X_train)
        X_test_scaled = X_scaler.transform(X_test)
        y_train_scaled = y_scaler.fit_transform(y_train.values.reshape(-1, 1)).flatten()
        y_test_scaled = y_scaler.transform(y_test.values.reshape(-1, 1)).flatten()

        return {
            "X_train": X_train,
            "y_train": y_train,
            "X_test": X_test,
            "y_test": y_test,
            "X_train_scaled": X_train_scaled,
            "y_train_scaled": y_train_scaled,
            "X_test_scaled": X_test_scaled,
            "y_test_scaled": y_test_scaled,
            "X_scaler": X_scaler,
            "y_scaler": y_scaler,
            "test_data": test_data,
            "features": features,
        }

    def train_mlp(self, data_dict, params):
        """Train MLP model using GPU acceleration."""
        print("Training MLP (Keras + GPU)...")

        mlp_model = self.model_factory.create_keras_mlp(
            data_dict["X_train_scaled"].shape[1], params
        )

        callbacks = [
            EarlyStopping(patience=20, restore_best_weights=True),
            ReduceLROnPlateau(patience=10, factor=0.5, min_lr=1e-7),
        ]

        batch_size = params["batch_size"]

        mlp_model.fit(
            data_dict["X_train_scaled"],
            data_dict["y_train_scaled"],
            epochs=200,
            batch_size=batch_size,
            validation_split=0.2,
            callbacks=callbacks,
            verbose=0,
        )

        y_pred_mlp_scaled = mlp_model.predict(data_dict["X_test_scaled"], verbose=0)
        y_pred_mlp = (
            data_dict["y_scaler"]
            .inverse_transform(y_pred_mlp_scaled.reshape(-1, 1))
            .flatten()
        )

        mlp_mape = self.mape(data_dict["y_test"], y_pred_mlp)
        mlp_mae = mean_absolute_error(data_dict["y_test"], y_pred_mlp)

        return {
            "predictions": y_pred_mlp,
            "mape": mlp_mape,
            "mae": mlp_mae,
            "params_used": params,
        }

    def train_random_forest(self, data_dict, params):
        """Train Random Forest model."""
        print("Training Random Forest...")

        rf_model = RandomForestRegressor(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_split=params["min_samples_split"],
            min_samples_leaf=params["min_samples_leaf"],
            max_features=params["max_features"],
            random_state=42,
            n_jobs=-1,
        )

        rf_model.fit(data_dict["X_train"], data_dict["y_train"])
        y_pred_rf = rf_model.predict(data_dict["X_test"])

        rf_mape = self.mape(data_dict["y_test"], y_pred_rf)
        rf_mae = mean_absolute_error(data_dict["y_test"], y_pred_rf)

        return {
            "predictions": y_pred_rf,
            "mape": rf_mape,
            "mae": rf_mae,
            "params_used": params,
        }

    def train_lstm(self, data_dict, params):
        """Train LSTM model using GPU acceleration."""
        print("Training LSTM (Keras + GPU)...")

        look_back = params["look_back"]
        X_train_seq, y_train_seq = self.model_factory.create_sequences(
            data_dict["X_train_scaled"], data_dict["y_train_scaled"], look_back
        )
        X_test_seq, y_test_seq = self.model_factory.create_sequences(
            data_dict["X_test_scaled"], data_dict["y_test_scaled"], look_back
        )

        print(f"Sequences: Train {X_train_seq.shape} | Test {X_test_seq.shape}")

        lstm_model = self.model_factory.create_lstm_keras(
            (look_back, data_dict["X_train_scaled"].shape[1]), params
        )

        callbacks = [
            EarlyStopping(patience=20, restore_best_weights=True),
            ReduceLROnPlateau(patience=10, factor=0.5, min_lr=1e-7),
        ]

        batch_size = params["batch_size"]

        lstm_model.fit(
            X_train_seq,
            y_train_seq,
            epochs=200,
            batch_size=batch_size,
            validation_split=0.2,
            callbacks=callbacks,
            verbose=0,
        )

        y_pred_lstm_scaled = lstm_model.predict(X_test_seq, verbose=0)
        y_pred_lstm = (
            data_dict["y_scaler"]
            .inverse_transform(y_pred_lstm_scaled.reshape(-1, 1))
            .flatten()
        )

        y_test_lstm = data_dict["y_test"].iloc[look_back:].values

        lstm_mape = self.mape(y_test_lstm, y_pred_lstm)
        lstm_mae = mean_absolute_error(y_test_lstm, y_pred_lstm)

        return {
            "predictions": y_pred_lstm,
            "y_true_adjusted": y_test_lstm,
            "test_index_adjusted": data_dict["test_data"].index[look_back:],
            "mape": lstm_mape,
            "mae": lstm_mae,
            "params_used": params,
        }

    def train_all_models(self):
        """Train all available models with optimized parameters."""
        # Load optimized parameters
        optuna_params = self.param_loader.load_optuna_params()

        # Prepare data
        data_dict = self.prepare_data()

        print("Training models with parameters...")
        results = {}

        # Train MLP
        if "mlp" in optuna_params:
            try:
                mlp_results = self.train_mlp(data_dict, optuna_params["mlp"])
                results["MLP"] = mlp_results
                print(f"MLP MAPE: {mlp_results['mape']:.3f}%")
            except Exception as e:
                print(f"MLP training failed: {e}")

        # Train Random Forest
        if "rf" in optuna_params:
            try:
                rf_results = self.train_random_forest(data_dict, optuna_params["rf"])
                results["RandomForest"] = rf_results
                print(f"Random Forest MAPE: {rf_results['mape']:.3f}%")
            except Exception as e:
                print(f"Random Forest training failed: {e}")

        # Train LSTM
        if "lstm" in optuna_params:
            try:
                lstm_results = self.train_lstm(data_dict, optuna_params["lstm"])
                results["LSTM"] = lstm_results
                print(f"LSTM MAPE: {lstm_results['mape']:.3f}%")
            except Exception as e:
                print(f"LSTM training failed: {e}")

        self.results = results
        self.data_dict = data_dict
        return results

    def generate_results_summary(self):
        """Generate and display results summary."""
        if not self.results:
            print("No results available. Train models first.")
            return

        print("RESULTS")
        print("=" * 40)

        # Create results DataFrame
        df_results = pd.DataFrame(
            {
                "Model": list(self.results.keys()),
                "MAPE (%)": [self.results[m]["mape"] for m in self.results.keys()],
                "MAE": [self.results[m]["mae"] for m in self.results.keys()],
            }
        ).sort_values("MAPE (%)")

        print(df_results.to_string(index=False, float_format="%.3f"))

        best_model = df_results.iloc[0]["Model"]
        best_mape = df_results.iloc[0]["MAPE (%)"]
        print(f"\nBest model: {best_model} (MAPE: {best_mape:.3f}%)")

        return df_results

    def create_comparison_plot(self):
        """Create interactive comparison plot of all model predictions."""
        if not self.results:
            print("No results available for plotting.")
            return

        fig = go.Figure()

        # Add actual values
        fig.add_trace(
            go.Scatter(
                x=self.data_dict["test_data"].index,
                y=self.data_dict["y_test"],
                mode="lines",
                name="Actual",
                line=dict(color="black", width=2),
            )
        )

        # Add model predictions
        colors = {"MLP": "blue", "RandomForest": "green", "LSTM": "red"}
        for model_name, model_data in self.results.items():
            if model_name == "LSTM":
                x_data = model_data["test_index_adjusted"]
                y_data = model_data["predictions"]
            else:
                x_data = self.data_dict["test_data"].index
                y_data = model_data["predictions"]

            fig.add_trace(
                go.Scatter(
                    x=x_data,
                    y=y_data,
                    mode="lines",
                    name=f'{model_name} ({model_data["mape"]:.2f}%)',
                    line=dict(color=colors.get(model_name, "orange")),
                )
            )

        fig.update_layout(
            title=f"Predictions vs Actual - {self.year} (All Models)",
            xaxis_title="Date",
            yaxis_title="Demand (MWh)",
            template="plotly_white",
            width=900,
            height=500,
        )

        fig.show()
        return fig

    def save_predictions(self, filename=None):
        """Save predictions to CSV file."""
        if not self.results:
            print("No results available to save.")
            return

        if filename is None:
            filename = f"predictions_gpu_ALL_MODELS_{self.year}.csv"

        pred_df = pd.DataFrame(
            {
                "datetime": self.data_dict["test_data"].index,
                "real": self.data_dict["y_test"],
            }
        )

        for model_name, model_data in self.results.items():
            if model_name == "LSTM":
                # LSTM: fill NaN at the beginning (look_back samples lost)
                lstm_preds = [np.nan] * (
                    len(self.data_dict["test_data"]) - len(model_data["predictions"])
                )
                lstm_preds.extend(model_data["predictions"])
                pred_df[f"pred_{model_name.lower()}"] = lstm_preds
            else:
                pred_df[f"pred_{model_name.lower()}"] = model_data["predictions"]

        pred_df.to_csv(filename, index=False)
        print(f"Predictions saved: {filename}")


def main():
    """Main execution function."""
    # Configuration
    VERSION = "full"  # "basic" or "full"
    YEAR = 2023  # Test year

    print(f"Version: {VERSION} | Test Year: {YEAR}")

    # Initialize trainer
    trainer = ModelTrainer(version=VERSION, year=YEAR)

    # Train all models
    results = trainer.train_all_models()

    if results:
        # Generate summary
        trainer.generate_results_summary()

        # Create comparison plot
        trainer.create_comparison_plot()

        # Save predictions
        trainer.save_predictions()

        print("\nTraining completed successfully!")
    else:
        print("No models were trained. Check parameter files and data availability.")


if __name__ == "__main__":
    main()
