# Options Trading Strategy: MSFT Backtest

A Python backtest that buys at-the-money calls or puts on Microsoft (MSFT) from January 2023 to December 2024, using technical indicators for signals and Black-Scholes for option prices.

## How it works

- Five indicators vote on direction: SMA, RSI, MACD, OBV and CMF
- ADX confirms the trend is strong enough to trade
- Each trade risks 5% of a simulated $100,000 account
- Positions close at +60%, at -40%, when the signal reverses, or near expiry
- Results include slippage and commissions, and are compared with buying and holding MSFT

## How to run

```
pip install numpy pandas scipy matplotlib yfinance
python OptionTradingStrategy.py
```

## Limitations

Option prices are modeled with Black-Scholes and estimated volatility, not real market quotes. The test covers one stock over two years. For education only, not investment advice.

## Author

Harsh Bijutkar. Completed during the Master of Quantitative Finance program at the University at Buffalo.
