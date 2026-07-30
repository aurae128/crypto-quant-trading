"""
Étape 3 - Finance quantitative de base
Sharpe ratio, VaR historique, et premier backtest d'une stratégie
de croisement de moyennes mobiles (MA crossover) vs buy & hold.

Prérequis : pip install pandas numpy
"""

import pandas as pd
import numpy as np


def load_data(path: str = "btc_data.csv") -> pd.DataFrame:
    df = pd.read_csv(path, index_col="date", parse_dates=True)
    return df


def sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.0, periods_per_year: int = 365) -> float:
    """
    Sharpe ratio annualisé : rendement excédentaire moyen / volatilité,
    mis à l'échelle annuelle.

    Formule : Sharpe = (mean(r) - rf) / std(r) * sqrt(periods_per_year)
    """
    excess_returns = returns - risk_free_rate / periods_per_year
    return (excess_returns.mean() / excess_returns.std()) * np.sqrt(periods_per_year)


def historical_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """
    VaR (Value at Risk) historique : le quantile empirique des rendements.
    VaR à 95% = la perte que tu ne dépasses PAS 95% du temps
    (autrement dit, 5% du temps, la perte est pire que ça).

    On prend directement le quantile 5% de la distribution empirique des
    rendements passés -- pas d'hypothèse de distribution (contrairement
    à la VaR paramétrique qui suppose une loi normale).
    """
    return returns.quantile(1 - confidence)


def backtest_ma_crossover(df: pd.DataFrame, short_window: int = 7, long_window: int = 30) -> pd.DataFrame:
    """
    Stratégie simple : on est long (acheteur) quand la MA courte est
    au-dessus de la MA longue, short (vendeur) sinon.

    Point crucial : le signal du jour t ne peut être exploité qu'à partir
    du jour t+1 (shift(1)) -- sinon on utilise une information qu'on n'aurait
    pas encore au moment de trader (lookahead bias / biais d'anticipation).
    """
    df = df.copy()
    df["ma_short"] = df["close"].rolling(window=short_window).mean()
    df["ma_long"] = df["close"].rolling(window=long_window).mean()

    # signal : +1 (long) si MA courte > MA longue, -1 (short) sinon
    df["signal"] = np.where(df["ma_short"] > df["ma_long"], 1, -1)

    # rendement de la stratégie = signal d'HIER * rendement d'AUJOURD'HUI
    df["strategy_returns"] = df["signal"].shift(1) * df["returns"]

    return df


def summarize_backtest(df: pd.DataFrame):
    strat_returns = df["strategy_returns"].dropna()
    buyhold_returns = df["returns"].dropna()

    cum_strategy = (1 + strat_returns).cumprod()
    cum_buyhold = (1 + buyhold_returns).cumprod()

    print("=" * 55)
    print("RÉSULTATS DU BACKTEST : MA Crossover vs Buy & Hold")
    print("=" * 55)
    print(f"Performance stratégie   : {(cum_strategy.iloc[-1] - 1) * 100:.2f} %")
    print(f"Performance buy & hold  : {(cum_buyhold.iloc[-1] - 1) * 100:.2f} %")
    print(f"Sharpe stratégie        : {sharpe_ratio(strat_returns):.4f}")
    print(f"Sharpe buy & hold       : {sharpe_ratio(buyhold_returns):.4f}")
    print(f"VaR 95% stratégie       : {historical_var(strat_returns) * 100:.2f} %")
    print(f"VaR 95% buy & hold      : {historical_var(buyhold_returns) * 100:.2f} %")
    print("=" * 55)


if __name__ == "__main__":
    df = load_data("btc_data.csv")

    # Sharpe et VaR sur le buy & hold simple
    print(f"Sharpe ratio (buy & hold) : {sharpe_ratio(df['returns'].dropna()):.4f}")
    print(f"VaR 95% journalière       : {historical_var(df['returns'].dropna()) * 100:.2f} %\n")

    # Backtest de la stratégie MA crossover
    df = backtest_ma_crossover(df)
    summarize_backtest(df)
