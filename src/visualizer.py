"""Visualization module for stock predictions."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class StockVisualizer:
    """Generate charts for stock analysis and predictions."""

    def __init__(self, output_dir: str = "output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        plt.style.use("seaborn-v0_8-darkgrid")

    def plot_predictions(
        self,
        actual: np.ndarray,
        predicted: np.ndarray,
        title: str = "BIST100 Price Prediction",
        save: bool = True,
    ) -> None:
        """Plot actual vs predicted prices."""
        fig, ax = plt.subplots(figsize=(14, 6))
        ax.plot(actual, label="Actual Price", color="#2196F3", linewidth=1.5)
        ax.plot(predicted, label="Predicted Price", color="#FF5722", linewidth=1.5, alpha=0.8)
        ax.set_title(title, fontsize=14)
        ax.set_xlabel("Time Steps")
        ax.set_ylabel("Price")
        ax.legend()
        plt.tight_layout()

        if save:
            fig.savefig(self.output_dir / "predictions.png", dpi=150)
        plt.show()

    def plot_training_history(self, history: dict, save: bool = True) -> None:
        """Plot training and validation loss."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].plot(history["loss"], label="Train Loss")
        axes[0].plot(history["val_loss"], label="Validation Loss")
        axes[0].set_title("Model Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss (MSE)")
        axes[0].legend()

        axes[1].plot(history["mae"], label="Train MAE")
        axes[1].plot(history["val_mae"], label="Validation MAE")
        axes[1].set_title("Model MAE")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("MAE")
        axes[1].legend()

        plt.tight_layout()
        if save:
            fig.savefig(self.output_dir / "training_history.png", dpi=150)
        plt.show()

    def plot_technical_indicators(self, df: pd.DataFrame, save: bool = True) -> None:
        """Plot price with technical indicators."""
        fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)

        axes[0].plot(df.index, df["Close"], label="Close", linewidth=1.2)
        axes[0].plot(df.index, df["SMA_20"], label="SMA 20", alpha=0.7)
        axes[0].plot(df.index, df["SMA_50"], label="SMA 50", alpha=0.7)
        axes[0].fill_between(df.index, df["BB_Upper"], df["BB_Lower"], alpha=0.1, color="gray")
        axes[0].set_title("Price & Moving Averages")
        axes[0].legend()

        axes[1].plot(df.index, df["MACD"], label="MACD", color="#2196F3")
        axes[1].plot(df.index, df["MACD_Signal"], label="Signal", color="#FF5722")
        axes[1].axhline(y=0, color="gray", linestyle="--", alpha=0.5)
        axes[1].set_title("MACD")
        axes[1].legend()

        axes[2].plot(df.index, df["RSI"], color="#9C27B0")
        axes[2].axhline(y=70, color="red", linestyle="--", alpha=0.5)
        axes[2].axhline(y=30, color="green", linestyle="--", alpha=0.5)
        axes[2].set_title("RSI")
        axes[2].set_ylim(0, 100)

        plt.tight_layout()
        if save:
            fig.savefig(self.output_dir / "technical_indicators.png", dpi=150)
        plt.show()
