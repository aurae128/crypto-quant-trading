"""
Étape 6 - Bot d'arbitrage : triangulaire + inter-exchange
Détecte en continu (websocket) deux types d'opportunités :
  1. Triangulaire : incohérence entre 3 paires sur UN SEUL exchange
  2. Inter-exchange : écart bid/ask entre PLUSIEURS exchanges différents

Dans les deux cas, le profit affiché tient compte des frais de transaction
réels -- une opportunité "brute" n'a aucun intérêt si les frais l'effacent.

Prérequis : pip install ccxt
"""

import ccxt
import ccxt.pro as ccxtpro
import asyncio
from datetime import datetime


# ============================================================
# PARTIE 1 : ARBITRAGE TRIANGULAIRE (un seul exchange, 3 paires)
# ============================================================

def check_triangular_arbitrage(price_btc_usdt: float, price_eth_usdt: float,
                                 price_eth_btc: float, fee_pct: float = 0.1) -> dict:
    """
    Teste les deux sens du cycle triangulaire USDT -> BTC -> ETH -> USDT
    (et son inverse), en appliquant les frais à CHAQUE étape du cycle
    (3 trades = 3 fois les frais, ça s'accumule vite).

    IMPORTANT : la paire cotée sur la plupart des exchanges est ETH/BTC
    (prix d'1 ETH exprimé en BTC), PAS BTC/ETH -- Binance par exemple n'a
    pas de marché "BTC/ETH", d'où l'erreur "does not have market symbol".
    """
    fee_multiplier = 1 - fee_pct / 100
    start = 10000  # montant de référence en USDT, arbitraire (juste pour le calcul en %)

    # Sens 1 : USDT -> BTC -> ETH -> USDT
    btc = (start / price_btc_usdt) * fee_multiplier
    eth = (btc / price_eth_btc) * fee_multiplier   # on DIVISE : eth_btc = BTC par ETH
    end_1 = (eth * price_eth_usdt) * fee_multiplier
    profit_1_pct = (end_1 - start) / start * 100

    # Sens 2 (inverse) : USDT -> ETH -> BTC -> USDT
    eth_2 = (start / price_eth_usdt) * fee_multiplier
    btc_2 = (eth_2 * price_eth_btc) * fee_multiplier  # on MULTIPLIE
    end_2 = (btc_2 * price_btc_usdt) * fee_multiplier
    profit_2_pct = (end_2 - start) / start * 100

    return {
        "profit_sens1_pct": profit_1_pct,   # USDT->BTC->ETH->USDT
        "profit_sens2_pct": profit_2_pct,   # USDT->ETH->BTC->USDT
        "opportunite": max(profit_1_pct, profit_2_pct) > 0,
    }


async def scan_triangular(exchange_name: str = "binance", interval_sec: float = 2.0):
    """Scanne en continu l'écart triangulaire BTC/USDT, ETH/USDT, BTC/ETH."""
    exchange = getattr(ccxtpro, exchange_name)()
    try:
        while True:
            try:
                # On récupère les 3 tickers -- idéalement en parallèle pour
                # minimiser le décalage temporel entre les 3 lectures de prix
                btc_usdt, eth_usdt, eth_btc = await asyncio.gather(
                    exchange.watch_ticker("BTC/USDT"),
                    exchange.watch_ticker("ETH/USDT"),
                    exchange.watch_ticker("ETH/BTC"),
                )
                result = check_triangular_arbitrage(
                    btc_usdt["last"], eth_usdt["last"], eth_btc["last"]
                )
                timestamp = datetime.now().strftime("%H:%M:%S")
                print(f"[{timestamp}] Triangulaire | sens1={result['profit_sens1_pct']:.3f}% "
                      f"sens2={result['profit_sens2_pct']:.3f}%"
                      f"{'  >>> OPPORTUNITÉ' if result['opportunite'] else ''}")
            except Exception as e:
                print(f"Erreur triangulaire : {e}")
                await asyncio.sleep(1)
            await asyncio.sleep(interval_sec)
    finally:
        await exchange.close()


# ============================================================
# PARTIE 2 : ARBITRAGE INTER-EXCHANGE (plusieurs exchanges, 1 paire)
# ============================================================

# Frais typiques par exchange (à ajuster selon ton niveau VIP / volume réel)
FEES = {"binance": 0.1, "kraken": 0.16, "coinbase": 0.6}  # en %


def check_inter_exchange_arbitrage(prices: dict) -> dict | None:
    """
    prices = { "binance": {"bid": ..., "ask": ...}, "kraken": {...}, ... }
    Cherche la meilleure paire (acheter sur X, vendre sur Y) en tenant
    compte des frais des DEUX exchanges impliqués.
    """
    best_opportunity = None

    for buy_exchange, buy_data in prices.items():
        for sell_exchange, sell_data in prices.items():
            if buy_exchange == sell_exchange:
                continue

            buy_price = buy_data["ask"]     # on achète au prix ask
            sell_price = sell_data["bid"]   # on vend au prix bid

            total_fee_pct = FEES.get(buy_exchange, 0.1) + FEES.get(sell_exchange, 0.1)
            gross_profit_pct = (sell_price - buy_price) / buy_price * 100
            net_profit_pct = gross_profit_pct - total_fee_pct

            if best_opportunity is None or net_profit_pct > best_opportunity["net_profit_pct"]:
                best_opportunity = {
                    "buy_exchange": buy_exchange,
                    "sell_exchange": sell_exchange,
                    "buy_price": buy_price,
                    "sell_price": sell_price,
                    "gross_profit_pct": gross_profit_pct,
                    "net_profit_pct": net_profit_pct,
                }

    return best_opportunity


async def scan_inter_exchange(exchange_names: list, symbol: str = "BTC/USDT",
                                interval_sec: float = 2.0):
    """Scanne en continu l'écart bid/ask entre plusieurs exchanges."""
    exchanges = {name: getattr(ccxtpro, name)() for name in exchange_names}
    try:
        while True:
            prices = {}
            for name, exchange in exchanges.items():
                try:
                    ticker = await exchange.watch_ticker(symbol)
                    prices[name] = {"bid": ticker["bid"], "ask": ticker["ask"]}
                except Exception as e:
                    print(f"[{name}] erreur : {e}")

            if len(prices) >= 2:
                best = check_inter_exchange_arbitrage(prices)
                timestamp = datetime.now().strftime("%H:%M:%S")
                marker = " >>> OPPORTUNITÉ NETTE" if best["net_profit_pct"] > 0 else ""
                print(f"[{timestamp}] {best['buy_exchange']}->{best['sell_exchange']} "
                      f"brut={best['gross_profit_pct']:.4f}% net={best['net_profit_pct']:.4f}%{marker}")

            await asyncio.sleep(interval_sec)
    finally:
        for exchange in exchanges.values():
            await exchange.close()


if __name__ == "__main__":
    import sys

    mode = sys.argv[1] if len(sys.argv) > 1 else "both"

    async def main():
        tasks = []
        if mode in ("triangular", "both"):
            tasks.append(scan_triangular("binance"))
        if mode in ("interexchange", "both"):
            tasks.append(scan_inter_exchange(["binance", "kraken", "coinbase"]))
        await asyncio.gather(*tasks)

    asyncio.run(main())
