# Glossaire — Finance quantitative & trading algo

Glossaire cumulatif construit au fil du projet. Chaque terme inclut une définition,
la formule/logique de calcul, et son utilité pratique.

---

## Statistiques de base

### P-value
Probabilité d'observer un résultat au moins aussi extrême que celui obtenu,
**si l'hypothèse nulle (H0) était vraie**. Ce n'est PAS la probabilité que H0 soit vraie.

### Seuil de significativité (α)
Seuil fixé à l'avance (convention : 0.05) en dessous duquel on rejette H0.
- p-value < α → on rejette H0 (résultat "significatif")
- p-value ≥ α → on ne rejette pas H0

### Hypothèse nulle (H0) / alternative (H1)
H0 = situation par défaut, "rien de spécial ne se passe".
H1 = ce qu'on cherche à démontrer.

---

## Séries temporelles

### Rendement journalier (returns)
Variation relative du prix d'un jour à l'autre.

**Formule** : `r_t = (P_t - P_{t-1}) / P_{t-1}`
**Code** : `df['close'].pct_change()`

### Moyenne mobile (MA - Moving Average)
Moyenne du prix sur une fenêtre glissante de N observations.

**Formule** : `MA_N(t) = (1/N) * Σ P_i` pour i de t-N+1 à t
**Code** : `df['close'].rolling(window=N).mean()`
**Usage** : lissage de tendance ; croisement MA courte/longue = signal technique classique.

### Volatilité glissante annualisée (vol30)
Écart-type des rendements sur une fenêtre de 30 jours, mis à l'échelle annuelle.

**Formule** : `vol30(t) = std(r_{t-29}...r_t) * √365`
**Code** : `df['returns'].rolling(30).std() * np.sqrt(365)`
**Usage** : mesure du risque / turbulence du marché à un instant donné.
**Limite** : la mise à l'échelle √365 suppose rendements indépendants et variance constante
(souvent faux en pratique — d'où l'usage d'une fenêtre glissante plutôt qu'un chiffre statique).

### Drawdown
Distance en % entre le prix actuel et le plus haut niveau jamais atteint jusqu'à cet instant.

**Formule** : `drawdown(t) = (P_t - max(P_1...P_t)) / max(P_1...P_t)`
**Code** :
```
df['cummax'] = df['close'].cummax()
df['drawdown'] = (df['close'] - df['cummax']) / df['cummax']
```
**Max drawdown** = `df['drawdown'].min()` → la pire chute jamais subie depuis un sommet.
**Usage** : métrique de risque "pire cas", complémentaire à la volatilité (moyenne).

### Stationnarité
Une série est stationnaire si ses propriétés statistiques (moyenne, variance) sont stables
dans le temps, sans dérive. Les prix bruts sont typiquement non-stationnaires ; les rendements
sont typiquement stationnaires — d'où la préférence pour modéliser les rendements en finance.

### Test ADF (Augmented Dickey-Fuller)
Test statistique de stationnarité.
- H0 : la série a une racine unitaire (non-stationnaire)
- H1 : la série est stationnaire
- p-value < 0.05 → on rejette H0 → série jugée stationnaire

**Code** : `statsmodels.tsa.stattools.adfuller(series)`
Doc : https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.adfuller.html

### Lag
Décalage temporel utilisé pour comparer une série à elle-même à un instant antérieur.
Lag=1 → hier, lag=7 → il y a 7 jours (une semaine), etc.

### Autocorrélation
Corrélation de Pearson entre une série et une version décalée (lag) d'elle-même.

**Formule** (lag k) :
`autocorr(k) = Σ(r_t - r̄)(r_{t-k} - r̄) / Σ(r_t - r̄)²`

**Code** : `df['returns'].autocorr(lag=k)` (un seul lag) ou `plot_acf(df['returns'], lags=20)` (plusieurs lags avec bande de confiance)

**Interprétation** :
- proche de 0 → pas de lien, proche d'une marche aléatoire
- positive → momentum (une hausse tend à être suivie d'une hausse)
- négative → mean-reversion (une hausse tend à être suivie d'une baisse)

**Piège** : tester plusieurs lags à la fois augmente le risque de faux positifs
(problème des tests multiples) — un lag isolé significatif doit être vérifié sur
plusieurs sous-périodes avant d'être considéré comme un vrai signal.

---

## Finance quantitative

### Sharpe ratio
Mesure de rendement ajusté du risque : combien de rendement "excédentaire" on obtient
par unité de volatilité prise.

**Formule** : `Sharpe = (mean(r) - rf) / std(r) * √periods_per_year`
où `rf` = taux sans risque (souvent ~0 en crypto).

**Code** :
```
excess = returns - rf/365
sharpe = (excess.mean() / excess.std()) * sqrt(365)
```
**Interprétation** : plus c'est élevé, mieux c'est. Repères généraux (actions/marchés classiques) :
< 1 = médiocre, 1-2 = correct, > 2 = très bon (mais la crypto étant plus volatile,
ces repères sont à relativiser).
**Limite** : suppose que la volatilité est LE bon proxy du risque — ne capture pas
les événements extrêmes (queues de distribution) ni le drawdown max.

### VaR (Value at Risk) historique
La perte que l'on ne dépasse pas dans X% des cas (ex: 95%), estimée directement à
partir de la distribution empirique des rendements passés (pas d'hypothèse de loi normale).

**Formule** : `VaR_95% = quantile(returns, 0.05)` (le 5e centile des rendements observés)
**Code** : `df['returns'].quantile(0.05)`
**Interprétation** : "VaR 95% = -4%" signifie : 95% du temps, la perte journalière ne
dépasse pas 4% ; 5% du temps (~1 jour sur 20), elle est pire que ça.
**Limite** : ne dit rien sur l'ampleur de la perte dans ce 5% des pires cas
(voir CVaR / Expected Shortfall pour ça, à creuser plus tard).

### Lookahead bias (biais d'anticipation)
Erreur de backtest où la stratégie utilise, sans s'en rendre compte, une information
qui n'aurait pas encore été disponible au moment réel de la décision de trading.

**Exemple concret** : utiliser le signal du jour t pour trader au jour t (au lieu de t+1).
**Correction** : toujours décaler le signal d'au moins une période avant de l'appliquer
au rendement correspondant.
**Code** : `df['signal'].shift(1) * df['returns']`
**Pourquoi c'est critique** : un backtest avec lookahead bias donne des résultats
artificiellement excellents qui ne se reproduiront jamais en trading réel.

### Backtest
Simulation d'une stratégie de trading sur des données historiques, pour évaluer
sa performance avant de risquer de l'argent réel. Doit toujours inclure : gestion
correcte du lookahead bias, frais de transaction, slippage (à ajouter aux étapes suivantes).



## VaR — méthodes de calcul (complément)

### VaR paramétrique
Suppose que les rendements suivent une loi normale, utilise directement la formule
théorique au lieu des données brutes.

**Formule** : `VaR_95% = μ + z_0.05 * σ` (z_0.05 ≈ -1.645, le quantile 5% de la loi normale standard)
**Code** :
```
from scipy.stats import norm
var_param = returns.mean() + norm.ppf(0.05) * returns.std()
```
**Limite** : sous-estime le risque si la vraie distribution a des queues plus épaisses
que la normale (cas fréquent en crypto).

### VaR Monte Carlo
Simule des milliers de scénarios de rendements possibles selon un modèle statistique,
puis prend le quantile 5% sur l'ensemble des scénarios simulés.

**Code** :
```
sim = np.random.normal(mu, sigma, 10000)
var_mc = np.percentile(sim, 5)
```
**Avantage** : flexible, peut incorporer des dynamiques plus réalistes (volatilité
variable, corrélations multi-actifs). **Limite** : dépend entièrement de la qualité
du modèle de simulation utilisé.

## Modélisation de la volatilité

### GARCH (Generalized AutoRegressive Conditional Heteroskedasticity)
Modèle qui prédit la volatilité de demain à partir des chocs et volatilités passés,
capturant le "clustering" de volatilité (périodes calmes suivies de périodes calmes,
périodes agitées suivies de périodes agitées).

**Formule (GARCH(1,1))** : `σ_t² = ω + α·ε_{t-1}² + β·σ_{t-1}²`
- `ω, α, β` = paramètres estimés sur les données historiques
- `ε_{t-1}²` = carré du choc (rendement inattendu) d'hier
- `σ_{t-1}²` = variance d'hier

**Code** :
```
from arch import arch_model
model = arch_model(returns, vol='Garch', p=1, q=1)
fitted = model.fit()
forecast = fitted.forecast(horizon=1)
```
**Différence avec vol30** : vol30 mesure naïvement (poids égal sur 30 jours, coupure
brutale) ; GARCH pondère intelligemment (mémoire qui s'estompe progressivement) et
peut PRÉDIRE la volatilité de demain, pas seulement mesurer celle du passé.
**Usage** : VaR dynamique, sizing de position adaptatif, pricing d'options, filtrage
de signaux selon le régime de volatilité.
**Limite** : suppose des paramètres stables ; s'adapte lentement à un vrai changement
structurel du marché.

## Backtesting avancé

### Commission / frais de transaction
Coût prélevé par l'exchange à chaque trade, en % du montant échangé.
Typiquement 0.1% sur les exchanges crypto (peut varier selon volume/exchange).
**Impact** : une stratégie qui trade fréquemment peut voir sa rentabilité
totalement effacée par l'accumulation des frais — toujours les inclure dans un backtest.

### Sizing (dimensionnement de position)
Combien de capital allouer à chaque trade. Ne jamais utiliser 100% du capital
disponible (pas de marge de sécurité pour payer les frais/variations).
**Code (backtrader)** : `cerebro.addsizer(bt.sizers.PercentSizer, percents=95)`

### Walk-forward validation
Découper l'historique en plusieurs sous-périodes consécutives et backtester
la stratégie séparément sur chacune (mêmes paramètres partout), pour juger
la **stabilité** de la performance dans le temps plutôt qu'un seul chiffre
agrégé qui peut cacher une grande variabilité (bonnes et mauvaises périodes
qui se compensent).
**Signal d'alerte** : rendement moyen positif mais écart-type élevé entre
les sous-périodes → la stratégie n'est probablement pas robuste, possible
coup de chance sur une tranche spécifique de l'historique.
**Version plus poussée (walk-forward optimization)** : ré-optimiser les
paramètres de la stratégie sur chaque fenêtre d'entraînement avant de
tester sur la fenêtre suivante (non couverte ici, étape ultérieure).

## Marchés réels — carnet d'ordres et arbitrage

### Bid / Ask
- **Bid** : meilleur prix d'ACHAT actuellement proposé sur le marché (quelqu'un veut acheter à ce prix). "Meilleur bid" = le PLUS HAUT (le plus avantageux pour un vendeur).
- **Ask** : meilleur prix de VENTE actuellement proposé sur le marché (quelqu'un veut vendre à ce prix). "Meilleur ask" = le PLUS BAS (le plus avantageux pour un acheteur).
- Sur un même carnet d'ordres, **ask > bid toujours** — sinon n'importe qui pourrait acheter au prix bas et revendre instantanément au prix haut sans risque ; ce genre d'écart se referme quasi-instantanément.

### Spread bid-ask (classique)
Différence entre l'ask et le bid, sur le MÊME exchange/carnet d'ordres.

**Formule** : `spread = ask - bid`
**Signe** : toujours positif (par construction du marché).
**Signification** : coût implicite de trading — la marge capturée par les market makers,
que tout trader paie en achetant/vendant rapidement.

### Spread inter-exchange ("spread d'arbitrage")
Différence entre le bid d'un exchange et l'ask d'un AUTRE exchange — à ne pas confondre
avec le spread bid-ask classique (calcul différent, contexte différent).

**Formule** : `spread_arbitrage = bid(exchange A) - ask(exchange B)`
**Signe normal** : généralement négatif ou proche de zéro (marché globalement efficient
entre exchanges).
**Signification** : si ce spread devient POSITIF, il y a une opportunité potentielle
d'arbitrage : acheter sur l'exchange à l'ask bas, revendre sur celui au bid haut
(avant prise en compte des frais/slippage réels, qui peuvent effacer l'opportunité).

### Carnet d'ordres (order book)
Liste de tous les ordres d'achat (bids) et de vente (asks) en attente sur un exchange,
triés par prix. Le bid le plus haut et l'ask le plus bas forment le "top of book" --
c'est ce que retourne `fetch_ticker` en version simplifiée.

## Pairs Trading / Statistical Arbitrage

### Cointégration
Propriété de deux séries temporelles où il existe une combinaison linéaire
d'entre elles qui est stationnaire (ne dérive pas indéfiniment), même si
chaque série individuellement ne l'est pas.

**Différence avec la corrélation** : la corrélation mesure le mouvement
conjoint à court terme (jour par jour) ; la cointégration garantit que
l'écart entre les deux séries revient toujours vers un niveau d'équilibre
sur le long terme. Deux séries peuvent être très corrélées SANS être
cointégrées (elles peuvent diverger indéfiniment malgré des mouvements
similaires au jour le jour) — c'est la cointégration, pas la corrélation,
qui justifie une stratégie de mean-reversion sur le spread.

### Test d'Engle-Granger
Test de cointégration entre deux séries. Techniquement : régresse une série
sur l'autre, puis applique un test ADF sur le résidu de cette régression.
- H0 : pas de cointégration (le résidu a une racine unitaire, non-stationnaire)
- p-value < 0.05 → on rejette H0 → séries jugées cointégrées

**Code** : `from statsmodels.tsa.stattools import coint`
`score, pvalue, _ = coint(series_A, series_B)`

### Hedge ratio
Coefficient qui pondère la seconde série dans le calcul du spread, pour
rendre celui-ci le plus stable/stationnaire possible. Obtenu par régression
linéaire (OLS) de A sur B.

**Formule** : `spread = A - hedge_ratio * B`
**Code** :
```
model = OLS(A, add_constant(B)).fit()
hedge_ratio = model.params['B']
```
**Pourquoi c'est nécessaire** : deux actifs n'ont généralement pas la même
échelle de prix (ex: BTC vs ETH) — sans ce ratio, un simple `A - B` ne
représenterait pas un écart économiquement significatif.

### Z-score (appliqué au spread)
Nombre d'écarts-types entre la valeur actuelle du spread et sa moyenne
récente glissante. Généralise le principe de mean-reversion (déjà vu sur
un prix seul) à l'écart entre deux actifs.

**Formule** : `zscore = (spread - moyenne_glissante) / écart_type_glissant`
**Usage en stratégie** :
- zscore élevé (ex: > +2) → spread anormalement haut → short A, long B
- zscore bas (ex: < -2) → spread anormalement bas → long A, short B
- zscore proche de 0 → sortie de position (retour à l'équilibre)

### Stratégie market-neutral
Stratégie qui prend simultanément une position longue et une position
courte (short), de sorte que le mouvement général du marché affecte peu
la performance — seul le mouvement RELATIF entre les deux actifs compte.
Le pairs trading en est l'exemple archétypal.

## Optimisation de portefeuille (Markowitz)

### Théorie moderne du portefeuille (Markowitz, 1952)
Cadre mathématique pour construire un portefeuille optimal en combinant
rendement attendu, volatilité, ET corrélations entre actifs. Insight clé :
la volatilité d'un portefeuille n'est PAS la moyenne pondérée des
volatilités individuelles -- combiner des actifs peu corrélés réduit le
risque total plus qu'une simple moyenne ne le suggérerait (diversification).

**Rendement du portefeuille** : `ret = w . mean_returns` (moyenne pondérée simple)
**Volatilité du portefeuille** : `vol = sqrt(w^T . Cov . w)` (dépend de TOUTE la
matrice de covariance, pas juste des volatilités individuelles)

### Frontière efficiente
Ensemble des portefeuilles offrant le meilleur rendement possible pour
chaque niveau de risque donné (ou le risque minimal pour chaque rendement
donné). Visualisée via simulation Monte Carlo (nuage de portefeuilles à
poids aléatoires) : les meilleurs portefeuilles bordent le nuage par le
haut-gauche.

### Portefeuille à Sharpe maximum / Variance minimum
Deux points particuliers sur la frontière efficiente, trouvés par
optimisation sous contraintes (scipy.optimize, méthode SLSQP) :
- **Sharpe max** : meilleur rendement ajusté du risque
- **Variance min** : risque le plus faible possible, sans considération
  du rendement attendu (repose uniquement sur la matrice de covariance,
  plus stable à estimer que les rendements moyens)

**Contraintes typiques** : somme des poids = 1 (tout le capital investi),
poids entre 0 et 1 (pas de vente à découvert / short).

### Erreur d'estimation (Michaud, 1989 — "estimation-error maximization")
Problème fondamental de Markowitz appliqué naïvement : les rendements
moyens attendus sont très difficiles à estimer précisément sur des
données financières bruitées (l'erreur-type de la moyenne peut être du
même ordre de grandeur que le rendement lui-même). L'optimiseur a alors
tendance à sur-parier massivement sur l'actif dont le rendement a été
*par chance* estimé le plus haut, produisant des allocations optimales
extrêmement instables d'une période à l'autre.

**Diagnostic** : erreur-type de la moyenne = écart-type / racine(n_observations).
Si cette erreur-type est proche du rendement moyen lui-même, l'estimation
n'est pas fiable.
**Solutions pratiques** : shrinkage des estimations, modèle Black-Litterman,
optimiser uniquement sur la variance (ignorer le rendement attendu),
contraintes de poids maximum par actif.

### Allocation glissante (rolling optimal weights)
Recalcul du portefeuille optimal à intervalles réguliers sur une fenêtre
glissante de données récentes (même logique que le walk-forward de
l'étape 4, appliquée à l'allocation de portefeuille plutôt qu'au backtest
d'une stratégie). Utile pour observer la stabilité (ou l'instabilité) de
l'allocation optimale dans le temps.
