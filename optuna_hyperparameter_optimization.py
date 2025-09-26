"""
Hyperparameter optimization script for energy demand forecasting models.

This script performs comprehensive hyperparameter optimization using Optuna
for Random Forest, MLP (TensorFlow/Keras), and LSTM models.
"""

import os
import warnings
import gc
from datetime import datetime
import json

import numpy as np
import pandas as pd
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

import tensorflow as tf
from keras.api.models import Sequential
from keras.api.layers import LSTM, Dense, Dropout
from keras.api.callbacks import EarlyStopping, ReduceLROnPlateau
from keras.api.optimizers import Adam


class OptimizationConfig:
    """Configuration settings for hyperparameter optimization."""

    def __init__(self):
        self.n_trials = {"rf": 100, "mlp": 150, "lstm": 80}
        self.timeout = 3600 * 6
        self.test_year = 2023
        self.random_state = 42


class DataProcessor:
    """Handles data loading, preprocessing and preparation for model training."""

    def __init__(self, data_path="datasets/data_total_filled.csv"):
        self.data_path = data_path

    def load_and_prepare_data(self):
        """Load and preprocess the energy demand dataset."""
        data = pd.read_csv(self.data_path)
        data["datetime"] = pd.to_datetime(data["datetime"])
        data = data.set_index("datetime")

        if "value" not in data.columns:
            raise ValueError("Column 'value' not found in dataset")

        if "season" in data.columns and data["season"].dtype == "object":
            season_map = {"Verao": 1, "Outono": 2, "Inverno": 3, "Primavera": 4}
            data["season_numeric"] = data["season"].map(season_map)

        basic_features = [
            "value",
            "year",
            "month",
            "day",
            "hour",
            "day_of_week",
            "day_of_year",
            "week_of_year",
            "is_weekend",
        ]

        if "season_numeric" in data.columns:
            basic_features.append("season_numeric")

        available_features = [f for f in basic_features if f in data.columns]
        data = data[available_features]

        data = data.asfreq("h").dropna()

        for col in data.columns:
            if data[col].dtype == "object":
                le = LabelEncoder()
                data[col] = le.fit_transform(data[col].astype(str))
            elif data[col].dtype == "bool":
                data[col] = data[col].astype(int)

        data = data.fillna(0)

        return data

    def prepare_train_test_data(self, data, test_year=2023):
        """Split data into training and test sets based on year."""
        train_data = data[data["year"] < test_year]
        cutoff = test_year - 4
        train_data = train_data[train_data["year"] > cutoff]
        test_data = data[data["year"] == test_year]

        feature_columns = ["hour", "day_of_week", "month", "year", "is_weekend"]

        for feat in ["quarter", "is_holiday", "season_numeric", "day_of_year"]:
            if feat in train_data.columns:
                feature_columns.append(feat)

        X_train = train_data[feature_columns]
        y_train = train_data["value"]
        X_test = test_data[feature_columns]
        y_test = test_data["value"]

        return X_train, y_train, X_test, y_test, feature_columns


class ModelOptimizer:
    """Main class for hyperparameter optimization of energy forecasting models."""

    def __init__(self, X_train, y_train, X_test, y_test, config):
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        self.config = config

        self._setup_gpu()

        warnings.filterwarnings("ignore")
        tf.get_logger().setLevel("ERROR")

    def _setup_gpu(self):
        """Configure GPU settings for TensorFlow."""
        physical_devices = tf.config.experimental.list_physical_devices("GPU")
        if len(physical_devices) > 0:
            tf.config.experimental.set_memory_growth(physical_devices[0], True)

    @staticmethod
    def mape(actual, pred):
        """Calculate Mean Absolute Percentage Error."""
        actual, pred = np.array(actual), np.array(pred)
        mask = actual != 0
        return np.mean(np.abs((actual[mask] - pred[mask]) / actual[mask])) * 100

    @staticmethod
    def create_sequences(data, target, look_back):
        """Create sequences for LSTM training."""
        X, y = [], []
        data_array = data.values if isinstance(data, pd.DataFrame) else data
        target_array = target.values if isinstance(target, pd.Series) else target

        for i in range(look_back, len(data_array)):
            X.append(data_array[i - look_back : i, :])
            y.append(target_array[i])
        return np.array(X), np.array(y)

    def optimize_random_forest(self):
        """Optimize Random Forest hyperparameters."""

        def objective(trial):
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=50),
                "max_depth": trial.suggest_int("max_depth", 10, 50),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
                "max_features": trial.suggest_categorical(
                    "max_features", ["sqrt", "log2"]
                ),
                "bootstrap": True,
                "random_state": self.config.random_state,
                "n_jobs": -1,
            }

            try:
                model = RandomForestRegressor(**params)
                model.fit(self.X_train, self.y_train)
                y_pred = model.predict(self.X_test)
                return self.mape(self.y_test, y_pred)
            except Exception:
                return float("inf")

        study = optuna.create_study(
            direction="minimize",
            sampler=TPESampler(seed=self.config.random_state),
            pruner=MedianPruner(n_startup_trials=3),
        )

        study.optimize(
            objective,
            n_trials=self.config.n_trials["rf"],
            timeout=self.config.timeout // 3,
        )

        return {
            "model": "random_forest",
            "best_params": study.best_params,
            "best_mape": study.best_value,
            "n_trials": len(study.trials),
            "timestamp": datetime.now().isoformat(),
        }

    def optimize_mlp(self):
        """Optimize MLP hyperparameters using TensorFlow/Keras."""

        def objective(trial):

            scaler_X = MinMaxScaler()
            scaler_y = MinMaxScaler()

            X_train_scaled = scaler_X.fit_transform(self.X_train)
            y_train_scaled = scaler_y.fit_transform(
                self.y_train.values.reshape(-1, 1)
            ).ravel()
            X_test_scaled = scaler_X.transform(self.X_test)

            n_layers = trial.suggest_int("n_layers", 2, 5)
            dropout = trial.suggest_float("dropout", 0.1, 0.4)
            learning_rate = trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True)
            batch_size = trial.suggest_categorical("batch_size", [32, 64, 128, 256])
            activation = trial.suggest_categorical("activation", ["relu", "tanh"])

            try:

                model = Sequential()

                first_layer_size = trial.suggest_int("layer_1_size", 64, 512, log=True)
                model.add(
                    Dense(
                        first_layer_size,
                        activation=activation,
                        input_shape=(self.X_train.shape[1],),
                    )
                )
                model.add(Dropout(dropout))

                for i in range(1, n_layers):
                    layer_size = trial.suggest_int(
                        f"layer_{i+1}_size", 32, 256, log=True
                    )
                    model.add(Dense(layer_size, activation=activation))
                    model.add(Dropout(dropout))

                model.add(Dense(1, activation="linear"))

                optimizer = Adam(learning_rate=learning_rate)
                model.compile(optimizer=optimizer, loss="mse", metrics=["mae"])

                callbacks = [
                    EarlyStopping(patience=15, restore_best_weights=True),
                    ReduceLROnPlateau(factor=0.5, patience=10, min_lr=1e-7),
                ]

                model.fit(
                    X_train_scaled,
                    y_train_scaled,
                    epochs=150,
                    batch_size=batch_size,
                    validation_split=0.2,
                    callbacks=callbacks,
                    verbose=0,
                )

                y_pred_scaled = model.predict(X_test_scaled, verbose=0)
                y_pred = scaler_y.inverse_transform(y_pred_scaled).ravel()
                mape_value = self.mape(self.y_test, y_pred)

                del model
                tf.keras.backend.clear_session()
                gc.collect()

                return mape_value

            except Exception:
                tf.keras.backend.clear_session()
                gc.collect()
                return float("inf")

        study = optuna.create_study(
            direction="minimize",
            sampler=TPESampler(seed=self.config.random_state),
            pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=10),
        )

        study.optimize(
            objective,
            n_trials=self.config.n_trials["mlp"],
            timeout=self.config.timeout // 3,
        )

        return {
            "model": "mlp",
            "best_params": study.best_params,
            "best_mape": study.best_value,
            "n_trials": len(study.trials),
            "timestamp": datetime.now().isoformat(),
            "framework": "tensorflow_keras",
        }

    def optimize_lstm(self):
        """Optimize LSTM hyperparameters using TensorFlow/Keras."""

        def objective(trial):

            scaler_features = MinMaxScaler()
            scaler_target = MinMaxScaler()

            X_train_scaled = scaler_features.fit_transform(self.X_train)
            y_train_scaled = scaler_target.fit_transform(
                self.y_train.values.reshape(-1, 1)
            ).ravel()
            X_test_scaled = scaler_features.transform(self.X_test)
            y_test_scaled = scaler_target.transform(
                self.y_test.values.reshape(-1, 1)
            ).ravel()

            look_back = trial.suggest_int("look_back", 24, 48, step=12)

            X_train_seq, y_train_seq = self.create_sequences(
                X_train_scaled, y_train_scaled, look_back
            )
            X_test_seq, y_test_seq = self.create_sequences(
                X_test_scaled, y_test_scaled, look_back
            )

            if len(X_train_seq) == 0:
                return float("inf")

            lstm_units = trial.suggest_int("lstm_units", 50, 200)
            dropout_rate = trial.suggest_float("dropout", 0.1, 0.3)
            batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])
            learning_rate = trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True)

            try:

                model = Sequential(
                    [
                        LSTM(
                            lstm_units,
                            return_sequences=True,
                            input_shape=(look_back, self.X_train.shape[1]),
                        ),
                        Dropout(dropout_rate),
                        LSTM(lstm_units // 2, return_sequences=False),
                        Dropout(dropout_rate),
                        Dense(1),
                    ]
                )

                model.compile(optimizer=Adam(learning_rate=learning_rate), loss="mse")

                early_stopping = EarlyStopping(patience=10, restore_best_weights=True)

                model.fit(
                    X_train_seq,
                    y_train_seq,
                    epochs=100,
                    batch_size=batch_size,
                    validation_split=0.2,
                    callbacks=[early_stopping],
                    verbose=0,
                )

                y_pred_scaled = model.predict(X_test_seq, verbose=0)
                y_pred = scaler_target.inverse_transform(
                    y_pred_scaled.reshape(-1, 1)
                ).ravel()
                y_true = self.y_test.iloc[look_back:].values

                mape_value = self.mape(y_true, y_pred)

                del model
                tf.keras.backend.clear_session()
                gc.collect()

                return mape_value

            except Exception:
                tf.keras.backend.clear_session()
                gc.collect()
                return float("inf")

        study = optuna.create_study(
            direction="minimize",
            sampler=TPESampler(seed=self.config.random_state),
            pruner=MedianPruner(n_startup_trials=3),
        )

        study.optimize(
            objective,
            n_trials=self.config.n_trials["lstm"],
            timeout=self.config.timeout // 3,
        )

        return {
            "model": "lstm",
            "best_params": study.best_params,
            "best_mape": study.best_value,
            "n_trials": len(study.trials),
            "timestamp": datetime.now().isoformat(),
        }

    def run_full_optimization(self, output_dir="datasets/optuna"):
        """Run complete hyperparameter optimization for all models."""
        os.makedirs(output_dir, exist_ok=True)
        print(f"Exporting optimization results to: {output_dir}")

        results = {}

        print("Optimizing Random Forest...")
        rf_results = self.optimize_random_forest()
        results["random_forest"] = rf_results

        with open(os.path.join(output_dir, "optuna_rf_results.json"), "w") as f:
            json.dump(rf_results, f, indent=2)

        print("Optimizing MLP...")
        mlp_results = self.optimize_mlp()
        results["mlp"] = mlp_results

        with open(os.path.join(output_dir, "optuna_mlp_results.json"), "w") as f:
            json.dump(mlp_results, f, indent=2)

        print("Optimizing LSTM...")
        lstm_results = self.optimize_lstm()
        results["lstm"] = lstm_results

        with open(os.path.join(output_dir, "optuna_lstm_results.json"), "w") as f:
            json.dump(lstm_results, f, indent=2)

        final_results = {
            "optimization_summary": results,
            "config": {
                "n_trials": self.config.n_trials,
                "timeout": self.config.timeout,
                "test_year": self.config.test_year,
                "random_state": self.config.random_state,
            },
            "completion_time": datetime.now().isoformat(),
        }

        with open(os.path.join(output_dir, "optuna_results_final.json"), "w") as f:
            json.dump(final_results, f, indent=2)

        return results


def main():
    """Main execution function."""

    config = OptimizationConfig()

    processor = DataProcessor()
    data = processor.load_and_prepare_data()
    X_train, y_train, X_test, y_test, features = processor.prepare_train_test_data(
        data, config.test_year
    )

    print(f"Training data shape: {X_train.shape}")
    print(f"Test data shape: {X_test.shape}")
    print(f"Features: {features}")

    optimizer = ModelOptimizer(X_train, y_train, X_test, y_test, config)
    results = optimizer.run_full_optimization()

    print("\nOptimization Results:")
    print("=" * 50)

    model_scores = [(model, data["best_mape"]) for model, data in results.items()]
    model_scores.sort(key=lambda x: x[1])

    for i, (model, mape) in enumerate(model_scores, 1):
        print(f"{i}. {model.upper()}: {mape:.4f}% MAPE")

    print("\nOptimization completed successfully!")


if __name__ == "__main__":
    main()
