"""
Étape 4 - Backtesting sérieux
Utilise backtrader pour un backtest réaliste (frais de transaction, sizing de
capital), puis ajoute une walk-forward validation pour tester la robustesse
de la stratégie sur plusieurs sous-périodes indépendantes.

Prérequis : pip install backtrader pandas numpy
"""

import backtrader as bt
import pandas as pd
import numpy as np


class MACrossStrategy(bt.Strategy):
    """
    Stratégie de croisement de moyennes mobiles.
    Achète quand MA courte croise au-dessus de MA longue, vend/ferme sinon.
    """
    params = (("short_window", 7), ("long_window", 30))

    def __init__(self):
        self.ma_short = bt.indicators.SMA(self.data.close, period=self.p.short_window)
        self.ma_long = bt.indicators.SMA(self.data.close, period=self.p.long_window)
        self.crossover = bt.indicators.CrossOver(self.ma_short, self.ma_long)

    def next(self):
        if not self.position:
            if self.crossover > 0:
                self.buy()
        elif self.crossover < 0:
            self.close()


def load_data(path: str = "btc_data.csv") -> pd.DataFrame:
    """
    Recharge les données de l'étape 1 et les met au format OHLCV attendu
    par backtrader (qui a besoin de open/high/low/close/volume, pas juste
    du close). À défaut de vraies données OHLCV, on approxime à partir
    du close -- à remplacer par de vraies données OHLCV si disponibles.
    """
    df = pd.read_csv(path, index_col="date", parse_dates=True)
    df.index = df.index.normalize()  # backtrader préfère un index sans heure/minute

    out = pd.DataFrame(index=df.index)
    out["close"] = df["close"]
    out["open"] = df["close"].shift(1).fillna(df["close"])
    out["high"] = out[["open", "close"]].max(axis=1)
    out["low"] = out[["open", "close"]].min(axis=1)
    out["volume"] = 0
    return out


def run_backtest(df: pd.DataFrame, cash: float = 10000.0, commission: float = 0.001) -> dict:
    """
    Lance un backtest complet avec :
      - cash de départ
      - commission par transaction (0.001 = 0.1%, typique d'un exchange crypto)
      - sizing à 95% du capital disponible (jamais 100%, pour garder une marge)
    """
    cerebro = bt.Cerebro()
    data_feed = bt.feeds.PandasData(dataname=df)
    cerebro.adddata(data_feed)
    cerebro.addstrategy(MACrossStrategy)

    cerebro.broker.setcash(cash)
    cerebro.broker.setcommission(commission=commission)
    cerebro.addsizer(bt.sizers.PercentSizer, percents=95)

    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name="sharpe",
                         timeframe=bt.TimeFrame.Days, annualize=True)
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
    cerebro.addanalyzer(bt.analyzers.Returns, _name="returns")
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trades")

    start_value = cerebro.broker.getvalue()
    results = cerebro.run()
    end_value = cerebro.broker.getvalue()

    strat = results[0]
    trades = strat.analyzers.trades.get_analysis()

    return {
        "start_value": start_value,
        "end_value": end_value,
        "total_return_pct": (end_value / start_value - 1) * 100,
        "sharpe": strat.analyzers.sharpe.get_analysis().get("sharperatio"),
        "max_drawdown_pct": strat.analyzers.drawdown.get_analysis()["max"]["drawdown"],
        "n_trades": trades.get("total", {}).get("total", 0),
    }


def walk_forward_validation(df: pd.DataFrame, n_splits: int = 4) -> pd.DataFrame:
    """
    Découpe l'historique en N sous-périodes consécutives et backteste la
    stratégie séparément sur chacune. L'idée : une stratégie robuste doit
    donner des résultats globalement cohérents sur plusieurs sous-périodes,
    pas seulement bien performer sur l'ensemble complet (qui peut cacher
    un seul trade chanceux qui masque une mauvaise performance ailleurs).

    Ce n'est pas encore un walk-forward "optimization" complet (qui ré-optimise
    les paramètres à chaque fenêtre) -- ici on garde les mêmes paramètres
    partout, et on regarde juste la stabilité des résultats dans le temps.
    """
    split_size = len(df) // n_splits
    results = []

    for i in range(n_splits):
        start_idx = i * split_size
        end_idx = (i + 1) * split_size if i < n_splits - 1 else len(df)
        sub_df = df.iloc[start_idx:end_idx].copy()

        if len(sub_df) < 40:  # trop court pour calculer MA30 correctement
            continue

        res = run_backtest(sub_df)
        res["period"] = f"{sub_df.index[0].date()} -> {sub_df.index[-1].date()}"
        results.append(res)

    return pd.DataFrame(results)


if __name__ == "__main__":
    df = load_data("btc_data.csv")

    print("=" * 60)
    print("BACKTEST SUR L'ENSEMBLE DE LA PÉRIODE")
    print("=" * 60)
    full_result = run_backtest(df)
    for k, v in full_result.items():
        print(f"{k:20s} : {v}")

    print("\n" + "=" * 60)
    print("WALK-FORWARD VALIDATION (4 sous-périodes)")
    print("=" * 60)
    wf_results = walk_forward_validation(df, n_splits=4)
    print(wf_results.to_string(index=False))

    print(f"\nRendement moyen sur les sous-périodes : {wf_results['total_return_pct'].mean():.2f}%")
    print(f"Écart-type du rendement (stabilité)    : {wf_results['total_return_pct'].std():.2f}%")
