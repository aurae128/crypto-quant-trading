# Crypto Quant Trading — Research & Backtesting Toolkit

A self-directed project exploring quantitative trading concepts on crypto
markets, built progressively from data handling to portfolio optimization.
Each module builds on the previous one — see `docs/glossaire.md` for the
full set of concepts and formulas used throughout.

## Structure

```
data_pipeline/          Market data ingestion (pandas/numpy fundamentals)
  btc_analysis.py          Returns, moving averages, rolling volatility, drawdown

statistics/              Statistical diagnostics on price series
  btc_visualisation.py      Stationarity (ADF test), autocorrelation, distribution analysis

backtesting/             Strategy backtesting infrastructure
  btc_backtest.py            Sharpe ratio, VaR, simple MA-crossover backtest
  btc_backtest_avance.py     Realistic backtest (backtrader): fees, position sizing,
                              walk-forward validation across sub-periods

arbitrage/                Real-time market connectivity & arbitrage detection
  multi_exchange_prices.py   Multi-exchange price snapshot (ccxt), bid/ask spread analysis
  paper_trading_bot.py       Real-time websocket mean-reversion paper trading bot
  arbitrage_bot.py           Triangular + inter-exchange arbitrage scanner (fee-adjusted)

portfolio_optimization/   Multi-asset strategies & portfolio theory
  pairs_trading.py            Cointegration testing (Engle-Granger), z-score mean-reversion
  markowitz_portfolio.py      Markowitz efficient frontier, Monte Carlo simulation,
                               rolling optimal allocation, 3D/animated visualizations

docs/
  glossaire.md              Full glossary of every statistical/financial concept used,
                             with formulas and code references (French)
```

## Key concepts covered

- Time series fundamentals: returns, rolling windows, stationarity (ADF), autocorrelation
- Risk metrics: Sharpe ratio, historical/parametric/Monte Carlo VaR, max drawdown
- Backtesting best practices: lookahead bias avoidance, transaction costs, walk-forward validation
- Statistical arbitrage: cointegration vs correlation, hedge ratio estimation, z-score strategies
- Market microstructure: bid/ask spreads, triangular arbitrage, inter-exchange arbitrage
- Modern Portfolio Theory: efficient frontier, Sharpe-maximizing & minimum-variance portfolios,
  the Markowitz estimation-error problem (Michaud, 1989)

## Requirements

```bash
pip install -r requirements.txt
```

## Notes

- All scripts fetch live/historical data via [ccxt](https://docs.ccxt.com/) — no API keys required
  for public market data.
- Backtests are for research/educational purposes — past performance on simulated or
  historical data does not guarantee future results.
- Several scripts (`arbitrage_bot.py`, `paper_trading_bot.py`) run continuously via
  websockets and are meant to be stopped manually (Ctrl+C).
