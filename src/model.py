"""LSTM model for stock price prediction."""

from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow import keras
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import LSTM, Bidirectional, Dense, Dropout
from tensorflow.keras.models import Sequential


class StockPredictor:
    """LSTM-based stock price predictor."""

    def __init__(
        self,
        sequence_length: int = 60,
        n_features: int = 8,
        lstm_units: tuple[int, ...] = (128, 64),
        dropout_rate: float = 0.2,
        learning_rate: float = 0.001,
        bidirectional: bool = True,
    ):
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.bidirectional = bidirectional
        self.model: Optional[Sequential] = None
        self.history = None

    def build_model(self) -> Sequential:
        """Build LSTM model architecture."""
        model = Sequential()

        for i, units in enumerate(self.lstm_units):
            return_seq = i < len(self.lstm_units) - 1
            input_shape = (self.sequence_length, self.n_features) if i == 0 else None

            layer = LSTM(units, return_sequences=return_seq)
            if self.bidirectional and i == 0:
                layer = Bidirectional(layer, input_shape=input_shape)
            elif input_shape:
                layer = LSTM(units, return_sequences=return_seq, input_shape=input_shape)

            model.add(layer)
            model.add(Dropout(self.dropout_rate))

        model.add(Dense(32, activation="relu"))
        model.add(Dense(1))

        optimizer = keras.optimizers.Adam(learning_rate=self.learning_rate)
        model.compile(optimizer=optimizer, loss="mse", metrics=["mae"])

        self.model = model
        return model

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        epochs: int = 100,
        batch_size: int = 32,
        validation_split: float = 0.1,
        checkpoint_path: str = "checkpoints/best_model.keras",
    ) -> dict:
        """Train the model."""
        if self.model is None:
            self.build_model()

        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)

        callbacks = [
            EarlyStopping(patience=15, restore_best_weights=True, monitor="val_loss"),
            ModelCheckpoint(checkpoint_path, save_best_only=True, monitor="val_loss"),
        ]

        self.history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=1,
        )
        return self.history.history

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Generate predictions."""
        if self.model is None:
            raise RuntimeError("Model not built or loaded")
        return self.model.predict(X, verbose=0).flatten()

    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        """Calculate performance metrics."""
        return {
            "mse": float(mean_squared_error(y_true, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred)),
        }

    def save(self, path: str) -> None:
        if self.model:
            self.model.save(path)

    def load(self, path: str) -> None:
        self.model = keras.models.load_model(path)
