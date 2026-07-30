"""
Étape 8 - Optimisation de portefeuille (Markowitz) : théorie moderne du
portefeuille, simulation Monte Carlo de la frontière efficiente, et
allocation optimale GLISSANTE dans le temps (le portefeuille optimal
recalculé à chaque fenêtre, pour observer comment il évolue).

Contient volontairement une illustration d'un problème célèbre et réel de
Markowitz : l'instabilité due à l'erreur d'estimation des rendements
attendus (Michaud, 1989 -- "estimation-error maximization").

Prérequis : pip install pandas numpy scipy matplotlib ccxt
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import ccxt


ASSETS = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "ADA/USDT", "LINK/USDT"]


# ============================================================
# PARTIE 1 : récupération des données multi-actifs
# ============================================================

def fetch_multi_asset_returns(symbols: list, exchange_name: str = "binance",
                                timeframe: str = "1d", limit: int = 1000,
                                since_date: str | None = None) -> pd.DataFrame:
    """
    Récupère les rendements journaliers de plusieurs actifs, alignés dans le temps.

    since_date : "YYYY-MM-DD" -- si fourni, pagine automatiquement au-delà de
    la limite de 1000 bougies par appel imposée par la plupart des exchanges,
    pour récupérer tout l'historique disponible depuis cette date (ex: depuis
    le lancement de Binance en 2019, ou depuis le listing de l'actif).
    """
    exchange = getattr(ccxt, exchange_name)()
    closes = {}

    for symbol in symbols:
        if since_date:
            since_ts = exchange.parse8601(f"{since_date}T00:00:00Z")
            all_ohlcv = []
            current_since = since_ts
            while True:
                batch = exchange.fetch_ohlcv(symbol, timeframe=timeframe,
                                              since=current_since, limit=1000)
                if not batch:
                    break
                all_ohlcv.extend(batch)
                current_since = batch[-1][0] + 1
                if len(batch) < 1000:
                    break
            ohlcv = all_ohlcv
        else:
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)

        df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["date"] = pd.to_datetime(df["timestamp"], unit="ms")
        name = symbol.split("/")[0]
        closes[name] = df.set_index("date")["close"]

    price_df = pd.DataFrame(closes).dropna()
    returns_df = price_df.pct_change().dropna()
    return returns_df


# ============================================================
# PARTIE 2 : mathématiques du portefeuille (cœur de Markowitz)
# ============================================================

def portfolio_performance(weights: np.ndarray, mean_returns: pd.Series,
                            cov_matrix: pd.DataFrame) -> tuple:
    """
    Rendement et volatilité d'un portefeuille selon la théorie moderne
    du portefeuille (Markowitz, 1952).

    Rendement du portefeuille = somme pondérée des rendements individuels
    Volatilité du portefeuille = PAS la moyenne pondérée des volatilités
    individuelles -- elle dépend aussi des corrélations entre actifs via
    la matrice de covariance (w^T . Cov . w). C'est cette non-linéarité
    qui permet la diversification : combiner des actifs peu corrélés
    réduit le risque total plus que ne le suggérerait une simple moyenne.
    """
    ret = np.dot(weights, mean_returns)
    vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    return ret, vol


def neg_sharpe(weights, mean_returns, cov_matrix, risk_free=0.0):
    """Fonction à MINIMISER pour trouver le Sharpe MAXIMUM (d'où le signe négatif)."""
    ret, vol = portfolio_performance(weights, mean_returns, cov_matrix)
    return -(ret - risk_free) / vol


def portfolio_volatility(weights, mean_returns, cov_matrix):
    return portfolio_performance(weights, mean_returns, cov_matrix)[1]


def optimize_portfolio(mean_returns: pd.Series, cov_matrix: pd.DataFrame,
                         objective: str = "sharpe") -> np.ndarray:
    """
    Trouve les poids optimaux via optimisation quadratique (scipy SLSQP).
    Contraintes : somme des poids = 1 (tout le capital investi),
                  chaque poids entre 0 et 1 (pas de short, pas de levier).
    """
    n = len(mean_returns)
    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1},)
    bounds = tuple((0, 1) for _ in range(n))
    init_guess = np.array([1 / n] * n)

    objective_fn = neg_sharpe if objective == "sharpe" else portfolio_volatility

    result = minimize(objective_fn, init_guess, args=(mean_returns.values, cov_matrix.values),
                       method="SLSQP", bounds=bounds, constraints=constraints)
    return result.x


# ============================================================
# PARTIE 3 : Monte Carlo pour visualiser la frontière efficiente
# ============================================================

def monte_carlo_portfolios(mean_returns: pd.Series, cov_matrix: pd.DataFrame,
                             n_portfolios: int = 5000) -> pd.DataFrame:
    """
    Génère des milliers de portefeuilles à poids ALÉATOIRES (pas optimisés),
    pour visualiser le nuage de points rendement/risque. La frontière
    efficiente optimisée (scipy) devrait border ce nuage par le haut-gauche
    (meilleur rendement pour un risque donné) -- une bonne façon de
    VÉRIFIER visuellement que l'optimisation exacte fait mieux que le hasard.
    """
    n_assets = len(mean_returns)
    results = []

    for _ in range(n_portfolios):
        weights = np.random.random(n_assets)
        weights /= np.sum(weights)  # normalise pour que la somme = 1
        ret, vol = portfolio_performance(weights, mean_returns.values, cov_matrix.values)
        results.append({"return": ret, "volatility": vol, "sharpe": ret / vol, "weights": weights})

    return pd.DataFrame(results)


# ============================================================
# PARTIE 4 : allocation optimale GLISSANTE (le portefeuille qui bouge dans le temps)
# ============================================================

def rolling_optimal_weights(returns_df: pd.DataFrame, window: int = 180,
                              step: int = 30) -> pd.DataFrame:
    """
    Recalcule le portefeuille optimal (Sharpe max) à intervalles réguliers,
    en utilisant uniquement les données des `window` derniers jours à
    chaque instant (donc, comme dans le walk-forward de l'étape 4, chaque
    calcul ignore tout ce qui s'est passé avant sa fenêtre).

    ATTENTION -- ce que ce calcul révèle souvent : à cause du problème
    d'erreur d'estimation (voir la doc du module), les poids optimaux
    peuvent sauter de façon erratique d'une fenêtre à l'autre (ex: 100%
    BTC puis 100% ETH deux mois plus tard) -- ce n'est PAS un bug, c'est
    une illustration réelle de l'instabilité de Markowitz "naïf" quand le
    rendement attendu est estimé sur peu de données très volatiles.
    """
    n_days = len(returns_df)
    records = []

    for i in range(window, n_days, step):
        window_returns = returns_df.iloc[i - window:i]
        mean_ann = window_returns.mean() * 365
        cov_ann = window_returns.cov() * 365

        weights = optimize_portfolio(mean_ann, cov_ann, objective="sharpe")
        record = dict(zip(returns_df.columns, weights))
        record["date"] = returns_df.index[i]
        records.append(record)

    return pd.DataFrame(records).set_index("date")


# ============================================================
# PARTIE 5 : visualisation
# ============================================================

def plot_efficient_frontier(mc_df: pd.DataFrame, max_sharpe_perf: tuple,
                              min_vol_perf: tuple, asset_names: list):
    fig, ax = plt.subplots(figsize=(10, 6))
    scatter = ax.scatter(mc_df["volatility"] * 100, mc_df["return"] * 100,
                          c=mc_df["sharpe"], cmap="viridis", alpha=0.4, s=8)
    plt.colorbar(scatter, label="Sharpe ratio")

    ax.scatter(max_sharpe_perf[1] * 100, max_sharpe_perf[0] * 100,
               marker="*", color="red", s=400, label="Sharpe max", edgecolors="black")
    ax.scatter(min_vol_perf[1] * 100, min_vol_perf[0] * 100,
               marker="*", color="blue", s=400, label="Variance min", edgecolors="black")

    ax.set_xlabel("Volatilité annualisée (%)")
    ax.set_ylabel("Rendement annualisé (%)")
    ax.set_title(f"Frontière efficiente (Monte Carlo) -- Actifs : {', '.join(asset_names)}")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("efficient_frontier.png", dpi=120)
    plt.close()


def plot_rolling_weights(weights_df: pd.DataFrame):
    """Stacked area chart : montre comment l'allocation optimale évolue dans le temps."""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.stackplot(weights_df.index, [weights_df[col] for col in weights_df.columns],
                 labels=weights_df.columns, alpha=0.85)
    ax.set_title("Évolution de l'allocation optimale (Sharpe max) dans le temps")
    ax.set_ylabel("Poids dans le portefeuille")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig("rolling_weights.png", dpi=120)
    plt.close()


def plot_rolling_weights_3d(weights_df: pd.DataFrame):
    """
    Version 3D en barres : axe X = temps, axe Y = actif, axe Z = poids.
    Permet de voir en un seul graphe statique la même information que le
    stacked area chart, mais avec chaque actif clairement séparé dans
    l'espace plutôt qu'empilé -- utile pour repérer visuellement les sauts
    brusques d'un actif à l'autre (le phénomène d'instabilité de Michaud).
    """
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (nécessaire pour projection='3d')

    fig = plt.figure(figsize=(13, 9))
    ax = fig.add_subplot(111, projection="3d")

    asset_names = list(weights_df.columns)
    n_dates = len(weights_df)
    n_assets = len(asset_names)
    colors = plt.cm.tab10(np.linspace(0, 1, n_assets))

    for i, asset in enumerate(asset_names):
        xs = np.arange(n_dates)
        ys = np.full(n_dates, i)
        zs = np.zeros(n_dates)
        dz = weights_df[asset].values
        ax.bar3d(xs, ys, zs, dx=0.6, dy=0.6, dz=dz, color=colors[i], alpha=0.85, shade=True)

    ax.set_xlabel("Temps")
    ax.set_ylabel("Actif")
    ax.set_zlabel("Poids")
    ax.set_yticks(range(n_assets))
    ax.set_yticklabels(asset_names)
    tick_step = max(1, n_dates // 8)
    tick_positions = np.arange(0, n_dates, tick_step)
    ax.set_xticks(tick_positions)
    ax.set_xticklabels([weights_df.index[i].strftime("%Y-%m") for i in tick_positions], rotation=45)
    ax.set_title("Évolution 3D de l'allocation optimale dans le temps")

    plt.savefig("rolling_weights_3d.png", dpi=120, bbox_inches="tight")
    plt.close()


def animate_efficient_frontier(returns_df: pd.DataFrame, window: int = 180,
                                 step: int = 15, n_mc_points: int = 400):
    """
    Anime la frontière efficiente (nuage Monte Carlo + portefeuille optimal)
    fenêtre par fenêtre glissante -- littéralement "un graphe qui bouge dans
    le temps" : à chaque frame, on recalcule le nuage et le point optimal sur
    une nouvelle tranche de 180 jours, ce qui montre comment le paysage
    rendement/risque lui-même se déforme au fil du temps (pas seulement les
    poids optimaux, mais le nuage entier de possibilités).
    """
    import matplotlib.animation as animation

    n_days = len(returns_df)
    frame_indices = list(range(window, n_days, step))

    frames_data = []
    for i in frame_indices:
        window_returns = returns_df.iloc[i - window:i]
        mean_ann = window_returns.mean() * 365
        cov_ann = window_returns.cov() * 365

        mc_df = monte_carlo_portfolios(mean_ann, cov_ann, n_portfolios=n_mc_points)
        best_weights = optimize_portfolio(mean_ann, cov_ann, objective="sharpe")
        best_ret, best_vol = portfolio_performance(best_weights, mean_ann.values, cov_ann.values)

        frames_data.append({
            "vol": mc_df["volatility"].values * 100,
            "ret": mc_df["return"].values * 100,
            "sharpe": mc_df["sharpe"].values,
            "best_vol": best_vol * 100,
            "best_ret": best_ret * 100,
            "date": returns_df.index[i],
        })

    all_vols = np.concatenate([f["vol"] for f in frames_data])
    all_rets = np.concatenate([f["ret"] for f in frames_data])
    xlim = (all_vols.min() * 0.9, all_vols.max() * 1.1)
    ylim = (all_rets.min() * 1.1, all_rets.max() * 1.1)

    fig, ax = plt.subplots(figsize=(9, 6))

    def update(frame_idx):
        ax.clear()
        data = frames_data[frame_idx]
        ax.scatter(data["vol"], data["ret"], c=data["sharpe"], cmap="viridis", alpha=0.5, s=15)
        ax.scatter(data["best_vol"], data["best_ret"], marker="*", color="red",
                   s=350, edgecolors="black", label="Sharpe max")
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel("Volatilité annualisée (%)")
        ax.set_ylabel("Rendement annualisé (%)")
        ax.set_title(f"Frontière efficiente glissante -- fenêtre se terminant {data['date'].strftime('%Y-%m-%d')}")
        ax.legend(loc="upper left")
        ax.grid(alpha=0.3)

    anim = animation.FuncAnimation(fig, update, frames=len(frames_data), interval=500)
    anim.save("efficient_frontier_animated.gif", writer="pillow", fps=2)
    plt.close()


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    print("Récupération de tout l'historique disponible (depuis 2021-01-01)...")
    returns_df = fetch_multi_asset_returns(ASSETS, since_date="2021-01-01")
    print(f"Période : {returns_df.index[0].date()} -> {returns_df.index[-1].date()} "
          f"({len(returns_df)} jours, {len(returns_df.columns)} actifs)")

    mean_ann = returns_df.mean() * 365
    cov_ann = returns_df.cov() * 365

    print("\n--- Rendements et volatilités annualisés individuels ---")
    for asset in returns_df.columns:
        print(f"{asset:6s} : rendement={mean_ann[asset]*100:7.2f}%  "
              f"vol={np.sqrt(cov_ann.loc[asset, asset])*100:6.2f}%")

    max_sharpe_weights = optimize_portfolio(mean_ann, cov_ann, objective="sharpe")
    min_vol_weights = optimize_portfolio(mean_ann, cov_ann, objective="min_vol")

    max_sharpe_perf = portfolio_performance(max_sharpe_weights, mean_ann.values, cov_ann.values)
    min_vol_perf = portfolio_performance(min_vol_weights, mean_ann.values, cov_ann.values)

    print("\n--- Portefeuille optimal (Sharpe max) ---")
    for name, w in zip(returns_df.columns, max_sharpe_weights):
        print(f"  {name}: {w*100:.1f}%")
    print(f"  -> Rendement={max_sharpe_perf[0]*100:.2f}%  Vol={max_sharpe_perf[1]*100:.2f}%  "
          f"Sharpe={max_sharpe_perf[0]/max_sharpe_perf[1]:.3f}")

    print("\n--- Portefeuille optimal (Variance min) ---")
    for name, w in zip(returns_df.columns, min_vol_weights):
        print(f"  {name}: {w*100:.1f}%")
    print(f"  -> Rendement={min_vol_perf[0]*100:.2f}%  Vol={min_vol_perf[1]*100:.2f}%  "
          f"Sharpe={min_vol_perf[0]/min_vol_perf[1]:.3f}")

    print("\nSimulation de 5000 portefeuilles aléatoires (Monte Carlo)...")
    mc_df = monte_carlo_portfolios(mean_ann, cov_ann, n_portfolios=5000)
    plot_efficient_frontier(mc_df, max_sharpe_perf, min_vol_perf, list(returns_df.columns))

    print("Calcul de l'allocation optimale glissante (fenêtre 180j, pas 15j)...")
    weights_df = rolling_optimal_weights(returns_df, window=180, step=15)
    plot_rolling_weights(weights_df)
    plot_rolling_weights_3d(weights_df)

    print("Génération de l'animation de la frontière efficiente glissante "
          "(peut prendre 1-2 minutes)...")
    animate_efficient_frontier(returns_df, window=180, step=15)

    print("\nGraphiques sauvegardés :")
    print("  - efficient_frontier.png (nuage Monte Carlo, période complète)")
    print("  - rolling_weights.png (aires empilées, allocation dans le temps)")
    print("  - rolling_weights_3d.png (3D : temps x actif x poids)")
    print("  - efficient_frontier_animated.gif (frontière qui évolue fenêtre par fenêtre)")
    print("\n--- Stabilité de l'allocation dans le temps ---")
    print(weights_df.round(2))
