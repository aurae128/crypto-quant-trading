"""
Étape 7 - Pairs Trading / Statistical Arbitrage (cointégration)

Principe : trouver deux actifs cointégrés (qui bougent ensemble sur le long
terme), calculer leur "spread" (écart), et trader le retour à la moyenne de
cet écart -- pas le prix de chaque actif individuellement.

Candidat naturel en crypto : BTC et ETH, historiquement très liés (même
cycle de marché, même sentiment, forte corrélation structurelle).

Prérequis : pip install pandas numpy statsmodels ccxt matplotlib
"""

import pandas as pd
import numpy as np
import ccxt
from statsmodels.tsa.stattools import coint, adfuller
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant


def fetch_pair_history(symbol_a: str = "BTC/USDT", symbol_b: str = "ETH/USDT",
                        exchange_name: str = "binance", timeframe: str = "1d",
                        limit: int = 500, since_date: str | None = None) -> pd.DataFrame:
    """
    Récupère l'historique OHLCV de deux actifs via ccxt, alignés sur le
    même index temporel (indispensable pour calculer un spread cohérent).

    since_date : date de départ au format "YYYY-MM-DD" (ex: "2020-01-01").
    Si fourni, récupère les données à partir de cette date plutôt que les
    N dernières bougies. Utile pour tester une période historique précise
    (ex: le bull run 2020-2021) plutôt que toujours les données les plus
    récentes.
    """
    exchange = getattr(ccxt, exchange_name)()

    def _fetch_one(symbol):
        since_ts = exchange.parse8601(f"{since_date}T00:00:00Z") if since_date else None
        all_ohlcv = []
        fetch_limit = 1000  # max habituel par requête sur la plupart des exchanges

        if since_ts:
            # Pagination : on récupère par blocs de 1000 bougies jusqu'à avoir
            # tout couvert, car l'API ne renvoie qu'un nombre limité de bougies
            # par appel -- essentiel pour une plage de 2 ans en daily (~730 jours)
            current_since = since_ts
            while True:
                batch = exchange.fetch_ohlcv(symbol, timeframe=timeframe,
                                              since=current_since, limit=fetch_limit)
                if not batch:
                    break
                all_ohlcv.extend(batch)
                current_since = batch[-1][0] + 1  # continue juste après la dernière bougie reçue
                if len(batch) < fetch_limit:
                    break  # plus de données disponibles, on s'arrête
        else:
            all_ohlcv = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)

        df = pd.DataFrame(all_ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["date"] = pd.to_datetime(df["timestamp"], unit="ms")
        return df.set_index("date")["close"]

    series_a = _fetch_one(symbol_a)
    series_b = _fetch_one(symbol_b)

    df = pd.DataFrame({"A": series_a, "B": series_b}).dropna()
    return df


def test_cointegration(df: pd.DataFrame) -> dict:
    """
    Test de cointégration d'Engle-Granger.

    ATTENTION à la nuance essentielle : corrélation != cointégration.
    - Corrélation : les deux séries bougent ensemble à COURT terme (même
      variations journalières), mais peuvent dériver indéfiniment l'une
      de l'autre sur le long terme.
    - Cointégration : il existe une combinaison linéaire des deux séries
      qui est STATIONNAIRE -- l'écart entre elles ne dérive jamais
      indéfiniment, il revient toujours vers un niveau d'équilibre.
    C'est la cointégration, pas la corrélation, qui justifie une stratégie
    de mean-reversion sur le spread.
    """
    score, pvalue, _ = coint(df["A"], df["B"])
    correlation = df["A"].corr(df["B"])

    return {
        "coint_statistic": score,
        "coint_pvalue": pvalue,
        "is_cointegrated": pvalue < 0.05,
        "correlation": correlation,
    }


def compute_spread_and_zscore(df: pd.DataFrame, window: int = 30) -> pd.DataFrame:
    """
    Calcule le hedge ratio (via régression linéaire), le spread, et son
    z-score glissant.

    Hedge ratio : combien d'unités de B pour neutraliser 1 unité de A dans
    le spread (ex: si hedge_ratio=15, le spread = prix_A - 15*prix_B).
    Ce ratio n'est PAS 1:1 en général -- les deux actifs ont des échelles
    de prix différentes (BTC >> ETH en valeur absolue).
    """
    df = df.copy()
    model = OLS(df["A"], add_constant(df["B"])).fit()
    hedge_ratio = model.params["B"]

    df["spread"] = df["A"] - hedge_ratio * df["B"]
    df["spread_mean"] = df["spread"].rolling(window).mean()
    df["spread_std"] = df["spread"].rolling(window).std()
    df["zscore"] = (df["spread"] - df["spread_mean"]) / df["spread_std"]

    return df, hedge_ratio


def backtest_pairs_strategy(df: pd.DataFrame, entry_z: float = 2.0,
                              exit_z: float = 0.5) -> pd.DataFrame:
    """
    Stratégie de pairs trading basée sur le z-score du spread :
    - zscore > +entry_z  : le spread est anormalement haut -> on parie sur
      sa baisse : short A, long B (position = -1)
    - zscore < -entry_z  : le spread est anormalement bas -> on parie sur
      sa hausse : long A, short B (position = +1)
    - |zscore| < exit_z  : le spread est revenu près de sa moyenne -> sortie

    Comme au chapitre backtest, le shift(1) est essentiel : la position
    d'aujourd'hui a été décidée HIER, on ne peut pas trader sur une
    information qu'on n'a pas encore.
    """
    df = df.copy()
    position = 0
    positions = []

    for z in df["zscore"]:
        if pd.isna(z):
            positions.append(0)
            continue
        if position == 0:
            if z > entry_z:
                position = -1
            elif z < -entry_z:
                position = 1
        else:
            if abs(z) < exit_z:
                position = 0
        positions.append(position)

    df["position"] = positions
    df["spread_return"] = df["spread"].diff()
    df["strategy_pnl"] = df["position"].shift(1) * df["spread_return"]

    return df


def summarize(df: pd.DataFrame, coint_result: dict, hedge_ratio: float):
    print("=" * 55)
    print("TEST DE COINTÉGRATION")
    print("=" * 55)
    print(f"Statistique Engle-Granger : {coint_result['coint_statistic']:.4f}")
    print(f"p-value                   : {coint_result['coint_pvalue']:.4f}")
    print(f"Cointégré ?               : {coint_result['is_cointegrated']}")
    print(f"Corrélation (à titre de comparaison) : {coint_result['correlation']:.4f}")
    print(f"Hedge ratio               : {hedge_ratio:.4f}")

    print("\n" + "=" * 55)
    print("BACKTEST DE LA STRATÉGIE PAIRS TRADING")
    print("=" * 55)
    cumulative_pnl = df["strategy_pnl"].cumsum()
    n_trades = (df["position"].diff() != 0).sum()
    sharpe = df["strategy_pnl"].mean() / df["strategy_pnl"].std() * np.sqrt(365)

    print(f"PnL cumulé final    : {cumulative_pnl.iloc[-1]:.2f}")
    print(f"Nombre de trades    : {n_trades}")
    print(f"Sharpe (annualisé)  : {sharpe:.4f}")
    print(f"Z-score actuel      : {df['zscore'].iloc[-1]:.2f}")


if __name__ == "__main__":
    print("Récupération des données BTC/USDT et ETH/USDT (2020-01-01 -> 2021-12-31)...")
    df = fetch_pair_history("BTC/USDT", "ETH/USDT", since_date="2020-01-01")
    df = df[df.index <= "2021-12-31"]  # on tronque à la fin de la période voulue
    print(f"Période couverte : {df.index[0].date()} -> {df.index[-1].date()} ({len(df)} jours)")

    coint_result = test_cointegration(df)
    df, hedge_ratio = compute_spread_and_zscore(df)
    df = backtest_pairs_strategy(df)

    summarize(df, coint_result, hedge_ratio)

    df.to_csv("pairs_btc_eth_2020_2021.csv")
    print("\nDonnées sauvegardées dans pairs_btc_eth_2020_2021.csv")
