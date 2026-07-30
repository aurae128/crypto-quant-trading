"""
Étape 5 - Connexion aux marchés réels (partie 2/2)
Streaming du prix BTC en temps réel via websocket (ccxt.pro), et un bot de
paper trading basique qui applique un signal de mean-reversion sans jamais
passer de vrai ordre -- uniquement pour observer le comportement en conditions
réelles avant de risquer du capital.

Prérequis : pip install ccxt (ccxt.pro est inclus depuis ccxt >= 4.0)
Doc websocket ccxt : https://docs.ccxt.com/#/README?id=websockets
"""

import ccxt.pro as ccxtpro
import asyncio
from datetime import datetime
from collections import deque


class PaperTradingBot:
    """
    Bot de paper trading : suit le prix en direct, calcule un signal simple
    de mean-reversion (basé sur l'écart au prix moyen récent), et LOGUE les
    décisions qu'il aurait prises -- sans jamais envoyer de vrai ordre.
    """

    def __init__(self, exchange_name: str = "binance", symbol: str = "BTC/USDT",
                 window_size: int = 20, threshold_pct: float = 0.5):
        self.exchange_name = exchange_name
        self.symbol = symbol
        self.window_size = window_size       # nombre de prix récents pour la moyenne
        self.threshold_pct = threshold_pct    # écart en % qui déclenche un signal
        self.price_history = deque(maxlen=window_size)
        self.position = None  # None, "long", ou "short" (simulé, jamais réel)
        self.cash = 10000.0
        self.btc_held = 0.0

    def compute_signal(self, current_price: float) -> str | None:
        """
        Signal de mean-reversion simple :
        - si le prix est bien AU-DESSUS de sa moyenne récente -> signal de vente
          (on parie sur un retour vers la moyenne)
        - si le prix est bien EN-DESSOUS -> signal d'achat
        """
        if len(self.price_history) < self.window_size:
            return None  # pas assez d'historique pour calculer une moyenne fiable

        avg_price = sum(self.price_history) / len(self.price_history)
        deviation_pct = (current_price - avg_price) / avg_price * 100

        if deviation_pct > self.threshold_pct:
            return "sell"
        elif deviation_pct < -self.threshold_pct:
            return "buy"
        return None

    def execute_paper_trade(self, signal: str, price: float):
        """Simule l'exécution d'un ordre -- ne touche à AUCUN vrai compte."""
        timestamp = datetime.now().strftime("%H:%M:%S")

        if signal == "buy" and self.position != "long":
            self.position = "long"
            print(f"[{timestamp}] PAPER TRADE -> ACHAT simulé @ {price:.2f}")
        elif signal == "sell" and self.position != "short":
            self.position = "short"
            print(f"[{timestamp}] PAPER TRADE -> VENTE simulée @ {price:.2f}")

    async def run(self, duration_seconds: int = 60):
        """
        Boucle principale : se connecte en websocket, reçoit les prix en direct,
        calcule le signal, logue la décision. S'arrête après duration_seconds
        (pour un test) -- en production, ce serait une boucle infinie avec
        gestion propre de l'arrêt (Ctrl+C, signal système, etc.).
        """
        exchange = getattr(ccxtpro, self.exchange_name)()
        start_time = asyncio.get_event_loop().time()

        try:
            while asyncio.get_event_loop().time() - start_time < duration_seconds:
                try:
                    # watch_ticker() est une fonction ASYNC qui attend le prochain
                    # message websocket -- pas de polling actif, l'exchange pousse
                    # l'info dès qu'elle change (bien plus efficace qu'interroger
                    # l'API toutes les X secondes).
                    ticker = await exchange.watch_ticker(self.symbol)
                    price = ticker["last"]

                    self.price_history.append(price)
                    signal = self.compute_signal(price)

                    if signal:
                        self.execute_paper_trade(signal, price)
                    else:
                        print(f"Prix reçu : {price:.2f} (pas de signal)")

                except Exception as e:
                    print(f"Erreur de connexion : {e}")
                    await asyncio.sleep(1)  # attend avant de retenter

        finally:
            await exchange.close()  # toujours bien fermer la connexion websocket


if __name__ == "__main__":
    bot = PaperTradingBot(exchange_name="binance", symbol="BTC/USDT",
                           window_size=20, threshold_pct=0.3)
    asyncio.run(bot.run(duration_seconds=120))
