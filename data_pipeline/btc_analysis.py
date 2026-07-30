"""
Étape 1 - Data handling avec pandas/numpy
Analyse de l'historique BTC/USD : rendements, moyennes mobiles,
volatilité glissante, drawdown maximum.

Prérequis : pip install pandas numpy requests
"""

import pandas as pd
import numpy as np
import requests


def fetch_btc_history(days: int = 365) -> pd.DataFrame:
    """
    Récupère l'historique des prix BTC/USD via l'API publique CoinGecko.
    Pas de clé API nécessaire pour cet usage basique.
    Doc API : https://www.coingecko.com/en/api/documentation
    """
    url = "https://api.coingecko.com/api/v3/coins/bitcoin/market_chart"
    params = {"vs_currency": "usd", "days": days, "interval": "daily"}

    response = requests.get(url, params=params)
    response.raise_for_status()  # lève une erreur si la requête échoue
    data = response.json()

    # data["prices"] est une liste de [timestamp_ms, prix]
    prices = data["prices"]

    df = pd.DataFrame(prices, columns=["timestamp", "close"])

    # Conversion du timestamp Unix (ms) en objet datetime lisible
    df["date"] = pd.to_datetime(df["timestamp"], unit="ms")

    # On met la date en index : c'est LA convention en finance,
    # ça permet resample(), rolling(), slicing par date, etc.
    df = df.set_index("date")
    df = df.drop(columns=["timestamp"])

    return df


def analyze(df: pd.DataFrame) -> pd.DataFrame:
    """Calcule les indicateurs de base sur la série de prix."""

    # --- Rendements journaliers ---
    # pct_change() calcule (prix_t - prix_t-1) / prix_t-1
    # équivalent "métier" de np.diff(prices) / prices[:-1]
    df["returns"] = df["close"].pct_change()

    # --- Moyennes mobiles ---
    # rolling(N) crée une fenêtre glissante de N observations,
    # .mean() applique la moyenne sur chaque fenêtre
    df["ma7"] = df["close"].rolling(window=7).mean()
    df["ma30"] = df["close"].rolling(window=30).mean()

    # --- Volatilité glissante ---
    # écart-type des rendements sur une fenêtre de 30 jours,
    # annualisé en multipliant par racine(365) (convention standard)
    df["vol30"] = df["returns"].rolling(window=30).std() * np.sqrt(365)

    # --- Drawdown ---
    # cummax() = le plus haut niveau atteint jusqu'à aujourd'hui (running max)
    df["cummax"] = df["close"].cummax()
    # drawdown = distance en % entre le prix actuel et ce plus haut
    df["drawdown"] = (df["close"] - df["cummax"]) / df["cummax"]

    return df


def summarize(df: pd.DataFrame) -> None:
    """Affiche un résumé lisible des résultats."""
    max_drawdown = df["drawdown"].min()  # le drawdown le plus négatif = le pire creux
    avg_vol = df["vol30"].mean()
    total_return = (df["close"].iloc[-1] / df["close"].iloc[0]) - 1

    print("=" * 50)
    print("RÉSUMÉ DE L'ANALYSE BTC/USD")
    print("=" * 50)
    print(f"Période : {df.index[0].date()} → {df.index[-1].date()}")
    print(f"Prix de départ   : {df['close'].iloc[0]:,.2f} $")
    print(f"Prix actuel      : {df['close'].iloc[-1]:,.2f} $")
    print(f"Rendement total  : {total_return * 100:.2f} %")
    print(f"Volatilité ann. (moy) : {avg_vol * 100:.2f} %")
    print(f"Drawdown maximum : {max_drawdown * 100:.2f} %")
    print("=" * 50)
    print("\nAperçu des 5 dernières lignes :\n")
    print(df[["close", "returns", "ma7", "ma30", "vol30", "drawdown"]].tail())


if __name__ == "__main__":
    btc = fetch_btc_history(days=365)
    btc = analyze(btc)
    summarize(btc)

    # Optionnel : sauvegarder pour réutiliser dans les prochaines étapes
    btc.to_csv("btc_data.csv")
    print("\nDonnées sauvegardées dans btc_data.csv")
