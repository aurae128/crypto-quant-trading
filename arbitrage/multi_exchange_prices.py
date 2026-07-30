"""
Étape 5 - Connexion aux marchés réels (partie 1/2)
Récupération de prix en direct sur plusieurs exchanges via ccxt.
C'est la brique de base commune à : paper trading, arbitrage inter-exchanges,
market making -- tout part de "être capable de lire le marché en temps réel".

Prérequis : pip install ccxt
Doc ccxt   : https://docs.ccxt.com/
"""

import ccxt
import time
from datetime import datetime


# Liste des exchanges qu'on veut suivre en parallèle.
# ccxt unifie l'API : le même code fonctionne quel que soit l'exchange choisi
# (chacun a normalement des différences d'API, ccxt les masque).
EXCHANGES = {
    "binance": ccxt.binance(),
    "kraken": ccxt.kraken(),
    "coinbase": ccxt.coinbase(),
}

SYMBOL = "BTC/USDT"  # Note : le symbole exact peut varier légèrement selon l'exchange
                       # (ex: coinbase utilise parfois BTC/USD plutôt que BTC/USDT)


def fetch_price(exchange_name: str, exchange: ccxt.Exchange, symbol: str) -> dict | None:
    """
    Récupère le prix courant (ticker) sur un exchange donné.
    Retourne None si l'appel échoue (symbole absent, exchange down, rate limit...)
    -- on ne veut JAMAIS qu'une erreur sur un exchange fasse planter tout le programme.
    """
    try:
        ticker = exchange.fetch_ticker(symbol)
        return {
            "exchange": exchange_name,
            "symbol": symbol,
            "bid": ticker["bid"],    # meilleur prix d'achat disponible (quelqu'un veut acheter à ce prix)
            "ask": ticker["ask"],    # meilleur prix de vente disponible (quelqu'un veut vendre à ce prix)
            "last": ticker["last"],  # dernier prix tradé
            "timestamp": datetime.now(),
        }
    except ccxt.NetworkError as e:
        print(f"[{exchange_name}] Erreur réseau : {e}")
        return None
    except ccxt.ExchangeError as e:
        print(f"[{exchange_name}] Erreur exchange (symbole invalide ?) : {e}")
        return None


def snapshot_all_exchanges(symbol: str = SYMBOL) -> list[dict]:
    """Interroge tous les exchanges de la liste et retourne les résultats valides."""
    results = []
    for name, exchange in EXCHANGES.items():
        price_data = fetch_price(name, exchange, symbol)
        if price_data is not None:
            results.append(price_data)
        time.sleep(exchange.rateLimit / 1000)  # respecte le rate limit propre à chaque exchange
    return results


def print_snapshot(results: list[dict]):
    """Affiche les prix de façon lisible, et calcule l'écart max entre exchanges."""
    if not results:
        print("Aucune donnée récupérée.")
        return

    print(f"\n{'Exchange':<12} {'Bid':>12} {'Ask':>12} {'Last':>12}")
    print("-" * 50)
    for r in results:
        print(f"{r['exchange']:<12} {r['bid']:>12.2f} {r['ask']:>12.2f} {r['last']:>12.2f}")

    # L'écart entre le bid le plus haut et l'ask le plus bas, c'est la base de
    # l'arbitrage : si bid_max > ask_min, il y a potentiellement une opportunité
    # (acheter là où c'est moins cher, revendre là où c'est plus cher).
    best_bid = max(results, key=lambda r: r["bid"])
    best_ask = min(results, key=lambda r: r["ask"])
    spread = best_bid["bid"] - best_ask["ask"]

    print(f"\nMeilleur bid : {best_bid['exchange']} @ {best_bid['bid']:.2f}")
    print(f"Meilleur ask : {best_ask['exchange']} @ {best_ask['ask']:.2f}")
    print(f"Écart (spread) : {spread:.2f} ({spread / best_ask['ask'] * 100:.3f}%)")
    if spread > 0:
        print(">>> Opportunité d'arbitrage potentielle détectée (avant frais/slippage)")


if __name__ == "__main__":
    print(f"Snapshot des prix BTC à {datetime.now()}")
    results = snapshot_all_exchanges()
    print_snapshot(results)
