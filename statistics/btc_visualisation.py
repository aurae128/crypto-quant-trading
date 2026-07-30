"""
Étape 2 - Visualisation et statistiques de base
Reprend les données de l'étape 1 (btc_data.csv) et :
  - visualise prix / moyennes mobiles / volatilité / drawdown
  - teste la stationnarité (ADF)
  - regarde l'autocorrélation des rendements

Prérequis : pip install pandas numpy matplotlib statsmodels
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf


def load_data(path: str = "btc_data.csv") -> pd.DataFrame:
    """Recharge les données sauvegardées à l'étape 1."""
    df = pd.read_csv(path, index_col="date", parse_dates=True)
    return df


def plot_price_and_ma(df: pd.DataFrame):
    """Affiche le prix avec ses deux moyennes mobiles."""
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df.index, df["close"], label="Prix BTC", linewidth=1)
    ax.plot(df.index, df["ma7"], label="MA 7 jours", linewidth=1)
    ax.plot(df.index, df["ma30"], label="MA 30 jours", linewidth=1)
    ax.set_title("Prix BTC/USD et moyennes mobiles")
    ax.set_ylabel("Prix ($)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("plot_price_ma.png", dpi=120)
    plt.close()


def plot_volatility_and_drawdown(df: pd.DataFrame):
    """Affiche volatilité glissante et drawdown sur deux sous-graphiques."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    axes[0].plot(df.index, df["vol30"] * 100, color="darkorange")
    axes[0].set_title("Volatilité annualisée glissante (30 jours)")
    axes[0].set_ylabel("Volatilité (%)")
    axes[0].grid(alpha=0.3)

    axes[1].fill_between(df.index, df["drawdown"] * 100, 0, color="crimson", alpha=0.4)
    axes[1].set_title("Drawdown")
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("plot_vol_drawdown.png", dpi=120)
    plt.close()


def plot_returns_distribution(df: pd.DataFrame):
    """Histogramme des rendements journaliers."""
    fig, ax = plt.subplots(figsize=(8, 5))
    df["returns"].dropna().hist(bins=50, ax=ax, color="steelblue", edgecolor="white")
    ax.set_title("Distribution des rendements journaliers")
    ax.set_xlabel("Rendement journalier")
    ax.set_ylabel("Fréquence")
    plt.tight_layout()
    plt.savefig("plot_returns_hist.png", dpi=120)
    plt.close()


def test_stationarity(series: pd.Series, name: str):
    """
    Test de Dickey-Fuller augmenté (ADF).
    H0 (hypothèse nulle) : la série N'EST PAS stationnaire (a une racine unitaire)
    Si p-value < 0.05 : on rejette H0 -> la série est stationnaire
    Doc : https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.adfuller.html
    """
    result = adfuller(series.dropna())
    print(f"\n--- Test ADF sur {name} ---")
    print(f"Statistique ADF : {result[0]:.4f}")
    print(f"p-value         : {result[1]:.4f}")
    if result[1] < 0.05:
        print("=> Stationnaire (on rejette H0)")
    else:
        print("=> Non-stationnaire (on ne rejette pas H0)")


def plot_autocorrelation(df: pd.DataFrame):
    """Trace l'autocorrélation des rendements sur 20 lags."""
    fig, ax = plt.subplots(figsize=(8, 4))
    plot_acf(df["returns"].dropna(), lags=20, ax=ax)
    ax.set_title("Autocorrélation des rendements journaliers")
    plt.tight_layout()
    plt.savefig("plot_autocorr.png", dpi=120)
    plt.close()


if __name__ == "__main__":
    df = load_data("btc_data.csv")

    plot_price_and_ma(df)
    plot_volatility_and_drawdown(df)
    plot_returns_distribution(df)
    plot_autocorrelation(df)

    test_stationarity(df["close"], "les PRIX")
    test_stationarity(df["returns"], "les RENDEMENTS")

    autocorr_lag1 = df["returns"].dropna().autocorr(lag=1)
    print(f"\nAutocorrélation des rendements (lag=1) : {autocorr_lag1:.4f}")

    print("\nGraphiques sauvegardés : plot_price_ma.png, plot_vol_drawdown.png, "
          "plot_returns_hist.png, plot_autocorr.png")
