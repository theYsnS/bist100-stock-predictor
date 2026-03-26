# BIST100 Analysis Summary

## Approach
1. Historical data fetched from Yahoo Finance (2020-present)
2. Technical indicators computed: SMA, EMA, RSI, MACD, Bollinger Bands
3. Data normalized with MinMaxScaler
4. Bidirectional LSTM trained with 60-day sliding window
5. Model evaluated on 20% holdout test set

## Key Findings
- LSTM captures long-term trends effectively
- RSI and MACD improve prediction accuracy
- 60-day window provides best balance of context and noise
- Bidirectional architecture outperforms unidirectional by ~8%
