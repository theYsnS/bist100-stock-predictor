"""Entry point for BIST100 Stock Price Predictor."""

import argparse

from src.backtester import Backtester
from src.data_loader import BISTDataLoader
from src.model import StockPredictor
from src.visualizer import StockVisualizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BIST100 Stock Price Predictor")
    parser.add_argument("--mode", choices=["train", "predict", "backtest"], default="train")
    parser.add_argument("--ticker", default="XU100.IS", help="Stock ticker symbol")
    parser.add_argument("--start-date", default="2020-01-01")
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--sequence-length", type=int, default=60)
    parser.add_argument("--model-path", default="checkpoints/best_model.keras")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    loader = BISTDataLoader(ticker=args.ticker, sequence_length=args.sequence_length)
    viz = StockVisualizer()

    print(f"Fetching data for {args.ticker}...")
    df = loader.fetch_data(start_date=args.start_date, end_date=args.end_date)
    print(f"Loaded {len(df)} records")

    X_train, X_test, y_train, y_test = loader.prepare_sequences()

    predictor = StockPredictor(
        sequence_length=args.sequence_length,
        n_features=X_train.shape[2],
    )

    if args.mode == "train":
        print("Building and training model...")
        predictor.build_model()
        history = predictor.train(X_train, y_train, epochs=args.epochs, batch_size=args.batch_size)

        predictions = predictor.predict(X_test)
        metrics = predictor.evaluate(y_test, predictions)
        print(f"\nResults: {metrics}")

        actual = loader.inverse_transform_price(y_test)
        predicted = loader.inverse_transform_price(predictions)
        viz.plot_predictions(actual, predicted)
        viz.plot_training_history(history)

    elif args.mode == "predict":
        predictor.load(args.model_path)
        predictions = predictor.predict(X_test[-1:])
        price = loader.inverse_transform_price(predictions)
        print(f"Predicted next price: {price[0]:.2f}")

    elif args.mode == "backtest":
        predictor.load(args.model_path)
        predictions = predictor.predict(X_test)

        actual = loader.inverse_transform_price(y_test)
        predicted = loader.inverse_transform_price(predictions)

        bt = Backtester()
        results = bt.run(actual, predicted)
        print(f"\nBacktest Results:")
        for k, v in results.items():
            if k != "portfolio_values":
                print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
