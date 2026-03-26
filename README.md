# BIST100 Stock Price Predictor

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13+-orange.svg)](https://tensorflow.org)
[![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-red.svg)](https://keras.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Deep learning model for predicting BIST100 stock index movements using LSTM (Long Short-Term Memory) neural networks. The system fetches real-time market data, computes technical indicators, and generates price predictions with backtesting capabilities.

## Features

- **LSTM Neural Network**: Bidirectional LSTM with configurable architecture
- **Technical Indicators**: SMA, EMA, RSI, MACD, Bollinger Bands
- **Real-time Data**: Fetches live data via Yahoo Finance API
- **Backtesting Engine**: Simulate trading strategies with performance metrics
- **Visualization**: Publication-quality charts for predictions and analysis
- **Performance Metrics**: MSE, MAE, RMSE, R² score, Sharpe Ratio

## Model Architecture

```
Input (sequence_length, features)
    │
    ▼
Bidirectional LSTM (128 units)
    │
    ▼
Dropout (0.2)
    │
    ▼
LSTM (64 units)
    │
    ▼
Dropout (0.2)
    │
    ▼
Dense (32, ReLU)
    │
    ▼
Dense (1, Linear) → Price Prediction
```

## Installation

```bash
git clone https://github.com/theYsnS/bist100-stock-predictor.git
cd bist100-stock-predictor
pip install -r requirements.txt
```

## Usage

```bash
# Train model
python main.py --mode train --ticker XU100.IS --epochs 100

# Predict next day
python main.py --mode predict --ticker XU100.IS

# Backtest strategy
python main.py --mode backtest --ticker XU100.IS --start-date 2023-01-01
```

## Results

The model achieves strong performance on BIST100 historical data:
- RMSE: ~1.2% of average price
- R² Score: 0.94+
- Directional Accuracy: ~68%

## Project Structure

```
bist100-stock-predictor/
├── src/
│   ├── data_loader.py     # Data fetching & preprocessing
│   ├── model.py           # LSTM model definition
│   ├── visualizer.py      # Chart generation
│   └── backtester.py      # Trading simulation
├── config/
│   └── model_config.yaml
├── main.py
├── requirements.txt
└── README.md
```

## License

MIT License - see [LICENSE](LICENSE) for details.
