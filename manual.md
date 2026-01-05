# TVTP-HMM Framework User Manual

**Version**: 1.0  
**Date**: January 2026  
**Framework**: Time-Varying Transition Probability Hidden Markov Model for NVO Regime Prediction

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Quick Start](#2-quick-start)
3. [Installation](#3-installation)
4. [Framework Overview](#4-framework-overview)
5. [Data Pipeline](#5-data-pipeline)
6. [Model Training](#6-model-training)
7. [Feature Selection](#7-feature-selection)
8. [Production Deployment](#8-production-deployment)
9. [Risk Analysis](#9-risk-analysis)
10. [Performance Optimization](#10-performance-optimization)
11. [Evaluation & Backtesting](#11-evaluation--backtesting)
12. [Troubleshooting](#12-troubleshooting)
13. [API Reference](#13-api-reference)
14. [Examples](#14-examples)

---

## 1. Introduction

### What is TVTP-HMM?

The Time-Varying Transition Probability Hidden Markov Model (TVTP-HMM) extends classical HMMs by allowing regime transition probabilities to depend on observable market conditions. Unlike standard HMMs where transition probabilities are constant, TVTP-HMM incorporates market signals like:

- VIX (volatility index) for market-wide risk sentiment
- XLV (healthcare sector ETF) for sector rotation detection
- LLY (Eli Lilly) for competitive dynamics in the GLP-1 market
- Volume indicators for institutional activity

### Key Advantages

| Feature | Benefit |
|---------|---------|
| Market-conditional transitions | Captures regime changes driven by observable events |
| Interpretable parameters | Explicit weights showing how VIX affects regime switches |
| Scenario analysis | What-if predictions for different market conditions |
| Regime-aware risk metrics | Portfolio risk conditioned on current regime |

### When to Use This Framework

**Ideal for**:
- Novo Nordisk (NVO) trading strategies
- Regime-switching portfolio allocation
- Risk management for pharmaceutical stocks
- Market timing based on volatility and sector signals

**Not suitable for**:
- High-frequency trading (daily granularity only)
- Non-financial time series without clear regimes
- Situations requiring real-time predictions (weekly refit recommended)

---

## 2. Quick Start

### 5-Minute Example

```python
from data.downloader import MarketDataDownloader
from data.feature_builder import FeatureBuilder
from models.tvtp_hmm import TVTPHMM
from config.settings import SYMBOLS, FEATURE_NAMES

# Step 1: Download data
downloader = MarketDataDownloader()
raw_data = downloader.download(
    symbols=SYMBOLS,
    start_date="2019-01-01",
    end_date="2024-12-31"
)

# Step 2: Build features
builder = FeatureBuilder()
returns, covariates, dates = builder.build_features(raw_data)

# Step 3: Train model
model = TVTPHMM(n_states=3, n_features=6)
model.fit(returns, covariates, max_iter=100, verbose=True)

# Step 4: Get today's regime
proba = model.predict_proba(returns, covariates)
current_regime = proba[-1]
print(f"Bull: {current_regime[0]:.1%}, Neutral: {current_regime[1]:.1%}, Bear: {current_regime[2]:.1%}")

# Step 5: Scenario analysis
scenarios = {
    'vix_spike': [2.0, 0.1, 0.05, 0.02, 0.01, 1.0],  # VIX z-score = 2.0
    'sector_rotation': [0.0, -0.05, -0.1, 0.0, 0.0, 1.0]  # XLV momentum negative
}
results = model.scenario_analysis(returns, covariates, scenarios)
print(results)
```

**Output**:
```
Iteration 0: LL = -1234.56
Iteration 10: LL = -1145.23
Iteration 20: LL = -1120.45
...
Converged at iteration 45

Bull: 72.3%, Neutral: 23.1%, Bear: 4.6%

Scenario Analysis:
vix_spike: 35.2% probability of regime change
sector_rotation: 18.7% probability of regime change
```

---

## 3. Installation

### Prerequisites

- Python >= 3.9
- Windows 10/11, macOS, or Linux
- 8 GB RAM minimum (16 GB recommended)
- Internet connection for data download

### Step-by-Step Installation

1. **Clone or extract the project**:
```bash
cd d:\HMM_NVO
```

2. **Create virtual environment**:
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Verify installation**:
```bash
# If using venv (recommended):
venv\Scripts\python.exe -m pytest tests/ -v --no-cov

# Or if venv is activated:
pytest tests/ -v
```

### Dependencies

Core packages:
- `numpy>=1.24.0` - Numerical computing
- `scipy>=1.11.0` - Statistical distributions (Student-t)
- `pandas>=2.0.0` - Data manipulation
- `yfinance>=0.2.28` - Market data download
- `numba>=0.57.0` - JIT compilation for Hamilton filter
- `joblib>=1.3.0` - Model persistence and parallel execution
- `scikit-learn>=1.3.0` - Feature selection utilities
- `pytest>=7.4.0` - Testing framework

### Directory Structure

```
d:\HMM_NVO\
├── config/             # Configuration files
├── data/               # Data download and feature engineering
├── models/             # HMM model implementations
├── inference/          # Hamilton filter, smoother, Viterbi
├── evaluation/         # Metrics, backtesting, visualization
├── analysis/           # Feature selection, Monte Carlo, benchmarking
├── pipelines/          # Production pipelines
├── scripts/            # CLI scripts
├── tests/              # Unit and integration tests
├── saved_models/       # Trained model artifacts
├── logs/               # Application logs
└── manual.md           # This file
```

---

## 4. Framework Overview

### Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    TVTP-HMM FRAMEWORK                       │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  DATA LAYER                                                 │
│  ├── MarketDataDownloader  (download + caching)            │
│  └── FeatureBuilder        (6 covariates)                  │
│                                                             │
│  MODEL LAYER                                                │
│  ├── TVTPHMM               (main model)                    │
│  ├── StudentTEmission      (state distributions)           │
│  └── TVTPTransition        (time-varying transitions)      │
│                                                             │
│  INFERENCE LAYER                                            │
│  ├── HamiltonFilter        (forward algorithm)             │
│  ├── KimSmoother           (backward algorithm)            │
│  └── ViterbiDecoder        (most likely path)              │
│                                                             │
│  ANALYSIS LAYER                                             │
│  ├── FeatureSelector       (greedy forward selection)      │
│  ├── MonteCarloSimulator   (risk analysis)                 │
│  └── PerformanceBenchmark  (profiling)                     │
│                                                             │
│  PRODUCTION LAYER                                           │
│  └── WeeklyRefitPipeline   (automated retraining)          │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### Model Components

#### 1. State Space
- **3 States**: Bull (high return, low volatility), Neutral (moderate), Bear (low return, high volatility)
- **Emission Distribution**: Student-t with state-specific degrees of freedom
  - Bull: nu=10 (moderate tails)
  - Neutral: nu=6 (heavier tails)
  - Bear: nu=4 (very heavy tails for crisis periods)

#### 2. Time-Varying Transitions

Instead of constant probabilities:
```
P(S_t = j | S_{t-1} = i) = a_ij  (constant)
```

TVTP-HMM uses:
```
P(S_t = j | S_{t-1} = i, Z_t) = softmax(W[i] @ Z_t)[j]
```

Where `Z_t` contains 6 covariates at time t.

#### 3. Covariates (Features)

| Feature | Description | Range | Interpretation |
|---------|-------------|-------|----------------|
| vix_zscore | VIX z-score (252-day) | [-3, +3] | Market fear level |
| vix_change_5d | 5-day VIX % change | [-50%, +50%] | Volatility momentum |
| xlv_momentum_20d | XLV 20-day return | [-20%, +20%] | Sector strength |
| nvo_vs_xlv | NVO vs XLV relative strength | [-15%, +15%] | Stock outperformance |
| lly_outperformance | LLY vs NVO 20-day return | [-15%, +15%] | Competitor pressure |
| volume_ratio | Volume / 20-day MA | [0.5, 2.0] | Institutional activity |

---

## 5. Data Pipeline

### 5.1 Downloading Market Data

#### Basic Usage

```python
from data.downloader import MarketDataDownloader
from config.settings import SYMBOLS

downloader = MarketDataDownloader()

# Download with default date range
raw_data = downloader.download(symbols=SYMBOLS)

# Custom date range
raw_data = downloader.download(
    symbols=['NVO', '^VIX', 'XLV', 'LLY', '^GSPC'],
    start_date="2019-01-01",
    end_date="2024-12-31"
)
```

#### Features

1. **Retry Logic**: Exponential backoff (2, 4, 8 seconds) with 3 attempts
2. **SQLite Caching**: Stores downloaded data with 1-day TTL
3. **Data Validation**:
   - Price jump detection (>20% triggers warning)
   - Volume > 0 check
   - Duplicate date removal

#### Cache Management

```python
# Check cache status
downloader = MarketDataDownloader(cache_ttl_days=1)
downloader.download(symbols=['NVO'])  # Uses cache if available

# Force refresh (ignore cache)
downloader = MarketDataDownloader(cache_ttl_days=0)
downloader.download(symbols=['NVO'])  # Always downloads fresh data

# Clear cache manually
import os
os.remove("data/cache/market_data.db")
```

### 5.2 Feature Engineering

#### Basic Usage

```python
from data.feature_builder import FeatureBuilder

builder = FeatureBuilder()
returns, covariates, dates = builder.build_features(raw_data)

print(f"Returns shape: {returns.shape}")        # (T,)
print(f"Covariates shape: {covariates.shape}")  # (T, 6)
print(f"Dates shape: {dates.shape}")            # (T,)
```

#### Advanced Configuration

```python
from data.feature_builder import FeatureBuilder
from config.settings import FEATURE_NAMES

# Custom rolling windows
builder = FeatureBuilder()
builder.vix_window = 126  # 6 months instead of 252 days

# Inspect feature values
returns, covariates, dates = builder.build_features(raw_data)
feature_df = pd.DataFrame(covariates, columns=FEATURE_NAMES, index=dates)
print(feature_df.describe())
```

#### Data Alignment

The FeatureBuilder automatically:
1. **Aligns on NVO trading days** (forward-fills missing values for indices/competitors)
2. **Drops first 60 observations** (warmup for 252-day rolling windows)
3. **Removes NaN values** (after feature computation)

---

## 6. Model Training

### 6.1 Basic Training

```python
from models.tvtp_hmm import TVTPHMM

# Initialize model
model = TVTPHMM(
    n_states=3,           # Bull/Neutral/Bear
    n_features=6,         # Number of covariates
    random_state=42       # Reproducibility
)

# Fit model
model.fit(
    returns=returns,
    covariates=covariates,
    max_iter=100,         # Maximum EM iterations
    tol=1e-6,             # Convergence tolerance
    verbose=True          # Print progress
)

# Check results
print(f"Log-likelihood: {model.log_likelihood_:.2f}")
print(f"AIC: {model.aic_:.2f}")
print(f"BIC: {model.bic_:.2f}")
print(f"Iterations: {model.n_iter_}")
```

**Output**:
```
Iteration 0: LL = -1234.56
Iteration 10: LL = -1145.23
Iteration 20: LL = -1120.45
...
Converged at iteration 45
Log-likelihood: -1098.34
AIC: 2234.68
BIC: 2310.45
Iterations: 45
```

### 6.2 Model Parameters

#### Emission Parameters

```python
params = model.get_parameters()

print("Emission Means (Bull/Neutral/Bear):")
print(params['emission']['mu'])

print("\nEmission Standard Deviations:")
print(params['emission']['sigma'])

print("\nDegrees of Freedom:")
print(params['emission']['nu'])
```

**Example Output**:
```
Emission Means (Bull/Neutral/Bear):
[0.0015, 0.0002, -0.0018]

Emission Standard Deviations:
[0.008, 0.012, 0.020]

Degrees of Freedom:
[9.2, 5.8, 4.1]
```

#### Transition Parameters

```python
# Average transition matrix (averaged over time)
avg_transitions = model.transition.get_average_transition_matrix(covariates)
print("Average Transition Matrix:")
print(avg_transitions)

# Feature weights for a specific transition (e.g., Bull -> Bear)
weights = model.transition.W[0, 2, :]  # From state 0 (Bull) to state 2 (Bear)
print("\nBull -> Bear transition weights:")
for i, name in enumerate(['intercept'] + FEATURE_NAMES):
    print(f"{name:20s}: {weights[i]:+.4f}")
```

**Example Output**:
```
Average Transition Matrix:
[[0.92 0.06 0.02]
 [0.15 0.72 0.13]
 [0.08 0.22 0.70]]

Bull -> Bear transition weights:
intercept           : -3.2145
vix_zscore          : +0.4523
vix_change_5d       : +0.2134
xlv_momentum_20d    : -0.1245
nvo_vs_xlv          : -0.0876
lly_outperformance  : +0.0654
volume_ratio        : +0.0321
```

### 6.3 Initialization Strategies

```python
from models.transitions import TVTPTransition

# Diagonal initialization (default)
transition = TVTPTransition(n_states=3, n_features=6, init_strategy='diagonal')

# Uniform initialization (all transitions equally likely)
transition = TVTPTransition(n_states=3, n_features=6, init_strategy='uniform')

# Random initialization
transition = TVTPTransition(n_states=3, n_features=6, init_strategy='random', random_state=42)
```

### 6.4 Convergence Troubleshooting

**Issue**: Model doesn't converge after 100 iterations

**Solutions**:
1. **Increase max_iter**: Try 200 iterations
2. **Better initialization**: Use k-means on returns to initialize emission means
3. **Reduce state count**: Try 2 states instead of 3
4. **Check data quality**: Ensure no NaN, infinite values

```python
# Better initialization
from sklearn.cluster import KMeans

kmeans = KMeans(n_clusters=3, random_state=42)
labels = kmeans.fit_predict(returns.reshape(-1, 1))

model = TVTPHMM(n_states=3, n_features=6)
# Manually set emission means from k-means
model.emission.mu = np.sort(kmeans.cluster_centers_.flatten())[::-1]
model.fit(returns, covariates, max_iter=200)
```

---

## 7. Feature Selection

### 7.1 Running Feature Selection

Feature selection identifies the most predictive covariates for regime transitions using greedy forward selection with walk-forward cross-validation.

#### CLI Interface

```bash
# Standard run (uses default settings)
python scripts/run_feature_selection.py

# Custom settings
python scripts/run_feature_selection.py \
    --improvement-threshold 0.01 \
    --n-folds 3 \
    --max-iter 50
```

#### Programmatic Interface

```python
from analysis.feature_selection import FeatureSelector
from models.tvtp_hmm import TVTPHMM
from config.settings import FEATURE_NAMES

selector = FeatureSelector(
    improvement_threshold=0.005,  # Minimum AUC improvement to continue
    n_cv_folds=5,                 # Cross-validation folds
    max_iter=50                   # EM iterations during selection (for speed)
)

result = selector.fit(
    returns=returns,
    covariates=covariates,
    dates=dates,
    feature_names=FEATURE_NAMES,
    model_class=TVTPHMM,
    n_states=3
)

# Inspect results
print(f"Selected features: {result.selected_features}")
print(f"Final AUC: {result.selection_history[-1]['auc']:.4f}")

# Get feature rankings
rankings = result.get_feature_importance()
print(rankings)
```

**Output**:
```
Evaluating feature: vix_zscore
  Fold 1/5: AUC = 0.6234
  Fold 2/5: AUC = 0.6145
  ...
  Average AUC: 0.6180
  Improvement: +0.1180
  [INFO] Added feature: vix_zscore

Evaluating feature: xlv_momentum_20d
  Fold 1/5: AUC = 0.6456
  ...
  Average AUC: 0.6405
  Improvement: +0.0225
  [INFO] Added feature: xlv_momentum_20d

...

Selected features: ['vix_zscore', 'xlv_momentum_20d', 'nvo_vs_xlv', 'volume_ratio']
Final AUC: 0.6523

Feature Rankings:
  feature              auc_contribution
0 vix_zscore           0.1180
1 xlv_momentum_20d     0.0225
2 nvo_vs_xlv           0.0098
3 volume_ratio         0.0020
```

### 7.2 Understanding Results

#### Selection History Plot

```python
result.plot_selection_history(save_path="feature_selection_history.png")
```

This generates a plot showing:
- AUC improvement as features are added
- Stopping point where improvement drops below threshold

#### Feature Importance

```python
importance = result.get_feature_importance()
print(importance)
```

Shows each feature's marginal contribution to transition prediction AUC.

#### Using Selected Features

```python
# Extract selected feature indices
selected_indices = [FEATURE_NAMES.index(f) for f in result.selected_features]

# Train final model with selected features only
final_covariates = covariates[:, selected_indices]
final_model = TVTPHMM(n_states=3, n_features=len(selected_indices))
final_model.fit(returns, final_covariates, max_iter=100)
```

### 7.3 Selection Criteria

The selector uses **average transition AUC** as the criterion:

1. For each CV fold:
   - Fit TVTP-HMM on training data
   - Predict regime probabilities on validation data
   - Compute AUC for each transition pair (Bull→Bear, Bear→Bull, etc.)
   - Average across all transition pairs

2. Average AUC across all CV folds

3. Add feature if improvement > threshold (default 0.5%)

**Why transition AUC?**
- Directly measures regime change prediction quality
- More relevant than classification accuracy (regimes persist)
- Robust to class imbalance

---

## 8. Production Deployment

### 8.1 Weekly Refit Pipeline

The production pipeline automatically refits the model weekly with the latest data.

#### CLI Interface

```bash
# Standard weekly run
python scripts/run_weekly_refit.py

# Custom configuration
python scripts/run_weekly_refit.py \
    --train-window 756 \
    --max-iter 100 \
    --verbose

# Check exit code
echo $?  # 0=success, 1=hard failure, 2=fallback used
```

#### Programmatic Interface

```python
from pipelines.weekly_refit import WeeklyRefitPipeline, RefitConfig

# Configure pipeline
config = RefitConfig(
    train_window_days=756,      # 3 years training data
    max_iter=100,               # EM iterations
    convergence_tol=1e-6,       # Convergence tolerance
    n_states=3,                 # Bull/Neutral/Bear
    max_versions_to_keep=12     # Keep 3 months of weekly models
)

# Run pipeline
pipeline = WeeklyRefitPipeline(config)
success = pipeline.run()

if success:
    print("[SUCCESS] Model fitted and saved")
else:
    print("[WARN] Fallback to previous model")
```

### 8.2 Model Versioning

Models are saved with timestamps:

```
saved_models/production/
├── tvtp_hmm_20260104.pkl
├── metadata_20260104.json
├── tvtp_hmm_20251228.pkl
├── metadata_20251228.json
...
```

Metadata includes:
- Training window (start/end dates)
- Convergence status
- Log-likelihood, AIC, BIC
- Number of EM iterations
- Selected features

#### Loading Latest Model

```python
from pipelines.weekly_refit import ModelPersistence

persistence = ModelPersistence(base_dir="saved_models/production")

# Load latest model
model = persistence.load_latest()
if model is None:
    print("[ERROR] No saved models found")
else:
    print(f"Loaded model from {model['metadata']['training_end']}")
```

### 8.3 Fallback Strategy

If model fitting fails (convergence failure):

1. **Log warning** with detailed failure information
2. **Use previous TVTP model** (not classical HMM fallback)
3. **Return exit code 2** for monitoring
4. **Retry on next weekly run**

Hard failure (exit code 1) only if:
- No data available
- No previous model exists

### 8.4 Automation with Cron

#### Windows Task Scheduler

```xml
<!-- weekly_refit.xml -->
<Task>
    <Exec>
        <Command>python</Command>
        <Arguments>d:\HMM_NVO\scripts\run_weekly_refit.py</Arguments>
        <WorkingDirectory>d:\HMM_NVO</WorkingDirectory>
    </Exec>
    <Triggers>
        <CalendarTrigger>
            <DaysOfWeek>Monday</DaysOfWeek>
            <StartTime>09:00:00</StartTime>
        </CalendarTrigger>
    </Triggers>
</Task>
```

Import: `schtasks /Create /XML weekly_refit.xml /TN "TVTP-HMM Weekly Refit"`

#### Linux/macOS Cron

```bash
# Edit crontab
crontab -e

# Add weekly run (every Monday at 9:00 AM)
0 9 * * 1 cd /path/to/HMM_NVO && /path/to/venv/bin/python scripts/run_weekly_refit.py >> logs/weekly_refit.log 2>&1
```

---

## 9. Risk Analysis

### 9.1 Monte Carlo Simulation

Generate 1000 scenarios for 3-month horizon to estimate portfolio risk.

#### CLI Interface

```bash
# Standard 3-month simulation
python scripts/run_monte_carlo.py \
    --model saved_models/production/tvtp_hmm_latest.pkl \
    --scenarios 1000 \
    --horizon 63

# Long-term simulation with custom output
python scripts/run_monte_carlo.py \
    --scenarios 5000 \
    --horizon 126 \
    --output results/simulations/mc_6month.pkl \
    --seed 42
```

#### Programmatic Interface

```python
from analysis.monte_carlo import MonteCarloSimulator
import joblib

# Load trained model
model = joblib.load("saved_models/production/tvtp_hmm_latest.pkl")

# Initialize simulator
simulator = MonteCarloSimulator(model=model, random_state=42)

# Fit covariate model (VAR(1) for covariate forecasting)
simulator.fit_covariate_model(covariates)

# Run simulation
result = simulator.simulate(
    initial_return=returns[-1],
    initial_covariates=covariates[-1],
    initial_state_probs=model.predict_proba(returns, covariates)[-1],
    n_scenarios=1000,
    horizon=63,  # 3 months
    n_jobs=-1    # Use all CPU cores
)

# Compute risk metrics
from analysis.monte_carlo import RiskMetrics

metrics = RiskMetrics.compute_all(result)
print(metrics)
```

**Output**:
```
Monte Carlo Risk Metrics (1000 scenarios, 63-day horizon)

Standard Metrics:
  VaR (95%):        -12.3%
  VaR (99%):        -18.7%
  CVaR (95%):       -15.4%
  Max Drawdown:     -23.1%
  P(loss > 10%):     8.2%

Regime-Aware Metrics:
  P(regime change):  45.3%
  Expected transitions: 0.82
  P(end in Bull):    52.1%
  P(end in Neutral): 31.4%
  P(end in Bear):    16.5%

Conditional Returns:
  Return | Bull:     +8.3%
  Return | Neutral:  +2.1%
  Return | Bear:     -7.2%
```

### 9.2 Scenario Analysis

What-if analysis for specific market conditions.

```python
# Define scenarios
scenarios = {
    'base_case': covariates[-1],  # Current market conditions
    
    'vix_spike': covariates[-1].copy(),
    # VIX z-score = 2.0 (high volatility)
    
    'sector_rotation': covariates[-1].copy(),
    # XLV momentum negative, NVO underperforms
}

# Modify scenario covariates
scenarios['vix_spike'][0] = 2.0  # vix_zscore
scenarios['sector_rotation'][2] = -0.10  # xlv_momentum_20d
scenarios['sector_rotation'][3] = -0.05  # nvo_vs_xlv

# Compute transition probabilities
results = model.scenario_analysis(returns, covariates, scenarios)

for name, p_change in results.items():
    print(f"{name:20s}: {p_change:.1%} probability of regime change")
```

**Output**:
```
base_case           : 12.3% probability of regime change
vix_spike           : 38.7% probability of regime change
sector_rotation     : 24.5% probability of regime change
```

### 9.3 Interpreting Risk Metrics

| Metric | Interpretation | Typical Range |
|--------|----------------|---------------|
| VaR (95%) | Worst loss expected 95% of time | -10% to -20% |
| CVaR (95%) | Average loss in worst 5% scenarios | 1.2-1.5x VaR |
| P(regime change) | Likelihood of transition in next period | 10-40% |
| Expected transitions | Average number of regime switches | 0.5-2.0 |

---

## 10. Performance Optimization

### 10.1 Benchmarking Training Time

```bash
# Profile full pipeline
python scripts/benchmark_training.py --profile-type full

# Profile model only (with synthetic data)
python scripts/benchmark_training.py --profile-type model --n-observations 1000

# Save results
python scripts/benchmark_training.py --output benchmarks/profile_20260104.json
```

**Output**:
```
Performance Benchmark Report
============================

Total Time: 3.45 minutes

Component Breakdown:
  data_download        :  45.2s  (21.8%)
  feature_engineering  :  12.3s  ( 5.9%)
  model_fitting        : 150.6s  (72.3%)
    E-step             :  95.4s  (45.9%)
    M-step             :  42.1s  (20.2%)
    Convergence check  :  13.1s  ( 6.2%)

EM Iterations: 67
  First iteration: 3.2s
  Last iteration:  1.8s
  Average:         2.2s

Bottlenecks:
  [HIGH] E-step consuming 45.9% of model fit time
         Recommendation: Enable Numba JIT compilation
         Expected speedup: 3-5x

Status: WITHIN TARGET (<10 minutes)
```

### 10.2 Enabling Numba Acceleration

```python
from inference.hamilton_filter import hamilton_filter_numba
from models.tvtp_hmm import TVTPHMM

# Create model with Numba-accelerated filter
model = TVTPHMM(n_states=3, n_features=6)

# Fit model (automatically uses Numba if available)
model.fit(returns, covariates, max_iter=100, use_numba=True)
```

**Expected speedup**: 3-5x for Hamilton filter (E-step)

### 10.3 Optimization Checklist

- [ ] SQLite cache enabled for data download
- [ ] Numba JIT compilation enabled for Hamilton filter
- [ ] K-means initialization for emission parameters
- [ ] Reduced max_iter during feature selection (50 vs 100)
- [ ] Parallel execution for Monte Carlo (n_jobs=-1)

---

## 11. Evaluation & Backtesting

### 11.1 Walk-Forward Backtesting

Evaluate model performance using rolling windows.

```python
from evaluation.backtester import RollingWindowBacktester, BacktestConfig
from models.tvtp_hmm import TVTPHMM

# Configure backtesting
config = BacktestConfig(
    train_window_days=756,  # 3 years
    test_window_days=21,    # 1 month
    step_size_days=21,      # Monthly refit
    min_train_size=504      # 2 years minimum
)

# Initialize backtester
backtester = RollingWindowBacktester(
    model_class=TVTPHMM,
    config=config
)

# Run backtest
results = backtester.run_backtest(
    returns=returns,
    covariates=covariates,
    dates=dates,
    model_kwargs={'n_states': 3, 'n_features': 6}
)

# Aggregate metrics
summary = backtester.aggregate_metrics(results)
print(summary)
```

**Output**:
```
Backtest Summary (30 folds)
===========================

Classification Metrics:
  Accuracy:     68.3% ± 4.2%
  Precision:    65.7% ± 5.1%
  Recall:       70.1% ± 4.8%
  F1 Score:     67.8% ± 4.5%

Probabilistic Metrics:
  Log-Loss:     0.82 ± 0.15
  Brier Score:  0.21 ± 0.04

Economic Metrics:
  Sharpe Ratio: 1.23 ± 0.34
  Max Drawdown: -15.2% ± 3.8%
  Calmar Ratio: 0.85 ± 0.22

Model Stability:
  Convergence Rate: 93.3%
  Avg Iterations:   52.1 ± 12.3
```

### 11.2 Visualization

```python
from evaluation.visualizer import HMMVisualizer

viz = HMMVisualizer(
    state_names=['Bull', 'Neutral', 'Bear'],
    state_colors=['green', 'gray', 'red']
)

# Regime probabilities over time
viz.plot_regime_probabilities(
    dates=dates,
    probabilities=model.predict_proba(returns, covariates),
    returns=returns,
    save_path="regime_probs.png"
)

# Transition heatmap
avg_transitions = model.transition.get_average_transition_matrix(covariates)
viz.plot_transition_heatmap(
    transition_matrix=avg_transitions,
    save_path="transition_heatmap.png"
)

# Comprehensive diagnostic
viz.plot_diagnostic_summary(
    model=model,
    returns=returns,
    covariates=covariates,
    dates=dates,
    save_path="diagnostics.png"
)
```

### 11.3 Metrics Reference

#### Classification Metrics

```python
from evaluation.metrics import HMMMetrics

metrics = HMMMetrics()

# Predict regimes
predicted = model.predict(returns, covariates)
predicted_probs = model.predict_proba(returns, covariates)

# Compute metrics (assuming you have true labels)
results = metrics.compute_all_metrics(
    y_true=true_regimes,
    y_pred=predicted,
    y_proba=predicted_probs,
    returns=returns
)

print(results['classification'])
print(results['probabilistic'])
print(results['economic'])
```

---

## 12. Troubleshooting

### Common Issues

#### Issue 1: Model doesn't converge

**Symptoms**:
```
Iteration 99: LL = -1234.56
Iteration 100: LL = -1233.12
[WARN] Maximum iterations reached without convergence
```

**Solutions**:
1. Increase `max_iter` to 200
2. Use k-means initialization for emission means
3. Check data quality (NaN, infinite values)
4. Try 2 states instead of 3

```python
# Better initialization
from sklearn.cluster import KMeans

kmeans = KMeans(n_clusters=3, random_state=42)
labels = kmeans.fit_predict(returns.reshape(-1, 1))

model = TVTPHMM(n_states=3, n_features=6)
model.emission.mu = np.sort(kmeans.cluster_centers_.flatten())[::-1]
model.fit(returns, covariates, max_iter=200)
```

#### Issue 2: Data download fails

**Symptoms**:
```
[ERROR] Failed to download NVO after 3 retries
```

**Solutions**:
1. Check internet connection
2. Verify symbol is correct (`NVO` for US-listed ADR, not `NOVO-B.CO`)
3. Use cache if available
4. Download manually and load from CSV

```python
# Manual CSV loading
import pandas as pd
nvo = pd.read_csv("nvo_data.csv", index_col='Date', parse_dates=True)
raw_data = {'NVO': nvo}
```

#### Issue 3: Numerical instability

**Symptoms**:
```
RuntimeWarning: divide by zero encountered in log
RuntimeWarning: invalid value encountered in multiply
```

**Solutions**:
1. Use log-space Hamilton filter
2. Check for zero variance in emissions
3. Ensure covariates are properly normalized

```python
from inference.hamilton_filter import hamilton_filter_log_space

# Use log-space filter (more stable)
proba, ll = hamilton_filter_log_space(
    returns, covariates, model.emission, model.transition, model.pi
)
```

#### Issue 4: Feature selection too slow

**Symptoms**:
Feature selection running >2 hours for 6 features

**Solutions**:
1. Reduce `max_iter` during selection (use 50 instead of 100)
2. Reduce `n_cv_folds` (use 3 instead of 5)
3. Use fewer candidate features

```python
selector = FeatureSelector(
    improvement_threshold=0.005,
    n_cv_folds=3,         # Reduced from 5
    max_iter=50           # Reduced from 100
)
```

### Debugging Tips

1. **Enable verbose logging**:
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

2. **Check data shapes**:
```python
print(f"Returns: {returns.shape}")
print(f"Covariates: {covariates.shape}")
print(f"Dates: {dates.shape}")
assert len(returns) == len(covariates) == len(dates)
```

3. **Inspect emission parameters**:
```python
params = model.get_parameters()
print("Means:", params['emission']['mu'])
print("Sigmas:", params['emission']['sigma'])
print("Nus:", params['emission']['nu'])

# Check for degenerate distributions
assert all(params['emission']['sigma'] > 1e-6)
assert all(params['emission']['nu'] > 2.0)
```

4. **Monitor EM progress**:
```python
model.fit(returns, covariates, max_iter=100, verbose=True)
# Should see monotonic increase in log-likelihood
```

---

## 13. API Reference

### 13.1 Core Classes

#### TVTPHMM

Main model class for time-varying transition probability HMM.

```python
class TVTPHMM:
    def __init__(
        self,
        n_states: int = 3,
        n_features: int = 6,
        random_state: int = 42
    )
    
    def fit(
        self,
        returns: np.ndarray,
        covariates: np.ndarray,
        max_iter: int = 100,
        tol: float = 1e-6,
        verbose: bool = False
    ) -> 'TVTPHMM'
    
    def predict_proba(
        self,
        returns: np.ndarray,
        covariates: np.ndarray,
        method: str = 'filter'  # 'filter', 'smoother', or 'viterbi'
    ) -> np.ndarray
    
    def predict(
        self,
        returns: np.ndarray,
        covariates: np.ndarray
    ) -> np.ndarray
    
    def scenario_analysis(
        self,
        returns: np.ndarray,
        covariates: np.ndarray,
        scenarios: Dict[str, np.ndarray]
    ) -> Dict[str, float]
    
    def summary(self) -> str
    
    def get_parameters(self) -> Dict
```

#### MarketDataDownloader

Download and cache market data from Yahoo Finance.

```python
class MarketDataDownloader:
    def __init__(
        self,
        cache_dir: str = "data/cache",
        cache_ttl_days: int = 1
    )
    
    def download(
        self,
        symbols: List[str],
        start_date: str = "2019-01-01",
        end_date: str = None
    ) -> Dict[str, pd.DataFrame]
```

#### FeatureBuilder

Build covariate matrix from raw market data.

```python
class FeatureBuilder:
    def build_features(
        self,
        raw_data: Dict[str, pd.DataFrame]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]
    # Returns: (returns, covariates, dates)
```

#### FeatureSelector

Greedy forward feature selection with cross-validation.

```python
class FeatureSelector:
    def __init__(
        self,
        improvement_threshold: float = 0.005,
        n_cv_folds: int = 5,
        max_iter: int = 50
    )
    
    def fit(
        self,
        returns: np.ndarray,
        covariates: np.ndarray,
        dates: np.ndarray,
        feature_names: List[str],
        model_class: type,
        n_states: int
    ) -> FeatureSelectionResult
```

#### WeeklyRefitPipeline

Automated weekly model retraining.

```python
class WeeklyRefitPipeline:
    def __init__(self, config: RefitConfig)
    
    def run(self) -> bool
    # Returns: True if successful, False if fallback used
```

#### MonteCarloSimulator

Scenario generation for risk analysis.

```python
class MonteCarloSimulator:
    def __init__(
        self,
        model: TVTPHMM,
        random_state: int = 42
    )
    
    def fit_covariate_model(
        self,
        covariates: np.ndarray
    ) -> 'MonteCarloSimulator'
    
    def simulate(
        self,
        initial_return: float,
        initial_covariates: np.ndarray,
        initial_state_probs: np.ndarray,
        n_scenarios: int,
        horizon: int,
        n_jobs: int = -1
    ) -> SimulationResult
```

### 13.2 Configuration Settings

All settings in `config/settings.py`:

```python
# Symbols
SYMBOLS = ['NVO', '^VIX', 'XLV', 'LLY', '^GSPC']

# Feature names
FEATURE_NAMES = [
    'vix_zscore',
    'vix_change_5d',
    'xlv_momentum_20d',
    'nvo_vs_xlv',
    'lly_outperformance',
    'volume_ratio'
]

# Model hyperparameters
N_STATES = 3
EM_MAX_ITER = 100
EM_TOL = 1e-6
MEAN_ORDERING_WEIGHT = 100.0

# Rolling windows
VIX_WINDOW = 252
MOMENTUM_WINDOW = 20
VOLUME_WINDOW = 20

# Paths
DATA_DIR = Path("data")
CACHE_DIR = DATA_DIR / "cache"
MODELS_DIR = Path("saved_models")
LOGS_DIR = Path("logs")
```

---

## 14. Examples

### Example 1: End-to-End Training Pipeline

```python
"""
Complete pipeline: data download -> feature engineering -> 
model training -> evaluation -> visualization
"""

from data.downloader import MarketDataDownloader
from data.feature_builder import FeatureBuilder
from models.tvtp_hmm import TVTPHMM
from evaluation.backtester import RollingWindowBacktester, BacktestConfig
from evaluation.visualizer import HMMVisualizer
from config.settings import SYMBOLS, FEATURE_NAMES

# 1. Download data
downloader = MarketDataDownloader()
raw_data = downloader.download(
    symbols=SYMBOLS,
    start_date="2019-01-01",
    end_date="2024-12-31"
)

# 2. Build features
builder = FeatureBuilder()
returns, covariates, dates = builder.build_features(raw_data)

# 3. Train model
model = TVTPHMM(n_states=3, n_features=6, random_state=42)
model.fit(returns, covariates, max_iter=100, verbose=True)

# 4. Backtest
config = BacktestConfig(
    train_window_days=756,
    test_window_days=21,
    step_size_days=21
)
backtester = RollingWindowBacktester(TVTPHMM, config)
results = backtester.run_backtest(
    returns, covariates, dates,
    model_kwargs={'n_states': 3, 'n_features': 6}
)

# 5. Visualize
viz = HMMVisualizer()
viz.plot_diagnostic_summary(
    model=model,
    returns=returns,
    covariates=covariates,
    dates=dates,
    save_path="diagnostics.png"
)

# 6. Summary
summary = backtester.aggregate_metrics(results)
print(summary)
```

### Example 2: Daily Regime Monitoring

```python
"""
Load latest production model and monitor today's regime
"""

from pipelines.weekly_refit import ModelPersistence
from data.downloader import MarketDataDownloader
from data.feature_builder import FeatureBuilder
import pandas as pd

# Load latest model
persistence = ModelPersistence(base_dir="saved_models/production")
model_data = persistence.load_latest()
model = model_data['model']

# Get recent data (100 days lookback)
downloader = MarketDataDownloader()
end_date = pd.Timestamp.now().strftime("%Y-%m-%d")
start_date = (pd.Timestamp.now() - pd.Timedelta(days=150)).strftime("%Y-%m-%d")

raw_data = downloader.download(
    symbols=['NVO', '^VIX', 'XLV', 'LLY', '^GSPC'],
    start_date=start_date,
    end_date=end_date
)

# Build features
builder = FeatureBuilder()
returns, covariates, dates = builder.build_features(raw_data)

# Get today's regime
proba = model.predict_proba(returns, covariates)
current = proba[-1]

print(f"Today's Regime Probabilities ({dates[-1]}):")
print(f"  Bull:    {current[0]:.1%}")
print(f"  Neutral: {current[1]:.1%}")
print(f"  Bear:    {current[2]:.1%}")

# Scenario analysis
scenarios = {
    'base_case': covariates[-1],
    'vix_spike': covariates[-1].copy()
}
scenarios['vix_spike'][0] = 2.0  # VIX z-score = 2.0

results = model.scenario_analysis(returns, covariates, scenarios)
print(f"\nScenario Analysis:")
print(f"  Current conditions: {results['base_case']:.1%} P(regime change)")
print(f"  If VIX spikes:      {results['vix_spike']:.1%} P(regime change)")
```

### Example 3: Portfolio Risk Analysis

```python
"""
Monte Carlo simulation for 3-month portfolio risk
"""

from analysis.monte_carlo import MonteCarloSimulator, RiskMetrics
import joblib

# Load model
model = joblib.load("saved_models/production/tvtp_hmm_latest.pkl")

# Initialize simulator
simulator = MonteCarloSimulator(model=model, random_state=42)
simulator.fit_covariate_model(covariates)

# Run 1000 scenarios
result = simulator.simulate(
    initial_return=returns[-1],
    initial_covariates=covariates[-1],
    initial_state_probs=model.predict_proba(returns, covariates)[-1],
    n_scenarios=1000,
    horizon=63,  # 3 months
    n_jobs=-1
)

# Compute metrics
metrics = RiskMetrics.compute_all(result)

print("3-Month Risk Assessment:")
print(f"  VaR (95%):        {metrics['var_95']:.1%}")
print(f"  VaR (99%):        {metrics['var_99']:.1%}")
print(f"  CVaR (95%):       {metrics['cvar_95']:.1%}")
print(f"  Max Drawdown:     {metrics['max_drawdown']:.1%}")
print(f"  P(loss > 10%):    {metrics['prob_loss_10pct']:.1%}")
print(f"\nRegime Dynamics:")
print(f"  P(regime change): {metrics['prob_regime_change']:.1%}")
print(f"  Expected transitions: {metrics['expected_transitions']:.2f}")

# Save results
result.save("results/simulations/mc_3month_20260104.pkl")
```

### Example 4: Feature Selection Workflow

```python
"""
Select most predictive features for regime transitions
"""

from analysis.feature_selection import FeatureSelector
from models.tvtp_hmm import TVTPHMM
from config.settings import FEATURE_NAMES
import joblib

# Run feature selection
selector = FeatureSelector(
    improvement_threshold=0.005,
    n_cv_folds=5,
    max_iter=50
)

result = selector.fit(
    returns=returns,
    covariates=covariates,
    dates=dates,
    feature_names=FEATURE_NAMES,
    model_class=TVTPHMM,
    n_states=3
)

# Inspect results
print("Selected Features:")
for f in result.selected_features:
    print(f"  - {f}")

# Plot selection history
result.plot_selection_history(save_path="feature_selection.png")

# Get feature importance
importance = result.get_feature_importance()
print("\nFeature Importance:")
print(importance)

# Train final model with selected features
selected_indices = [FEATURE_NAMES.index(f) for f in result.selected_features]
final_covariates = covariates[:, selected_indices]

final_model = TVTPHMM(n_states=3, n_features=len(selected_indices))
final_model.fit(returns, final_covariates, max_iter=100, verbose=True)

# Save
joblib.dump(final_model, "saved_models/tvtp_hmm_selected_features.pkl")
```

---

## Appendix A: Mathematical Background

### A.1 TVTP-HMM Formulation

**State space**: S_t ∈ {1, 2, 3} (Bull, Neutral, Bear)

**Emission distribution** (Student-t):
```
r_t | S_t = s ~ t(mu_s, sigma_s^2, nu_s)
```

**Time-varying transition probability**:
```
P(S_t = j | S_{t-1} = i, Z_t) = softmax(W[i] @ Z_t)[j]

where:
  Z_t = [1, z_1t, z_2t, ..., z_6t]'  (intercept + 6 covariates)
  W[i, j, :] = weight vector for transition i -> j
```

**EM Algorithm**:

E-step (Hamilton filter):
```
xi[t, s] = P(S_t = s | y_1:t, Z_1:t)
```

M-step updates:
- Emission parameters: method of moments
- Transition weights: gradient ascent on log-likelihood

### A.2 Feature Definitions

1. **VIX z-score**:
```
z_t = (VIX_t - mean(VIX_{t-252:t})) / std(VIX_{t-252:t})
```

2. **XLV momentum**:
```
mom_t = (XLV_t - XLV_{t-20}) / XLV_{t-20}
```

3. **NVO relative strength**:
```
rs_t = mom_NVO_t - mom_XLV_t
```

---

## Appendix B: Performance Benchmarks

Typical performance on 5 years of daily data (1260 observations):

| Operation | Time | Notes |
|-----------|------|-------|
| Data download | 30-60s | Depends on network, uses cache |
| Feature engineering | 5-10s | Fast pandas operations |
| Model fitting (no Numba) | 3-5 min | 60-80 EM iterations |
| Model fitting (with Numba) | 1-2 min | 3-5x speedup on E-step |
| Feature selection | 30-60 min | 6 features x 5 CV folds |
| Monte Carlo (1000 scenarios) | 3-5s | Parallel execution |
| Weekly refit | 3-4 min | With Numba, cached data |

Target: Weekly refit completes in <10 minutes

---

## Appendix C: References

### Key Papers

1. **Kim, C. (1994)**. Dynamic Linear Models with Markov-Switching. *Journal of Econometrics*, 60, 1-22.
   - Foundation for TVTP formulation

2. **Hamilton, J. (1989)**. A New Approach to the Economic Analysis of Nonstationary Time Series. *Econometrica*, 57, 357-384.
   - Hamilton filter algorithm

3. **Diebold, F., Lee, J., & Weinbach, G. (1994)**. Regime switching with time-varying transition probabilities. *Business Cycles: Durations, Dynamics, and Forecasting*.
   - Time-varying transitions empirical application

4. **Filardo, A. (1994)**. Business-cycle phases and their transitional dynamics. *Journal of Business & Economic Statistics*, 12(3), 299-308.
   - Leading indicators for regime prediction

### Software

- NumPy: https://numpy.org/
- SciPy: https://scipy.org/
- Pandas: https://pandas.pydata.org/
- yfinance: https://github.com/ranaroussi/yfinance
- Numba: https://numba.pydata.org/

---

## Appendix D: Glossary

**AIC (Akaike Information Criterion)**: Model selection metric balancing fit and complexity

**BIC (Bayesian Information Criterion)**: Similar to AIC, stronger penalty for parameters

**Covariate**: Observable variable used to predict transition probabilities (e.g., VIX)

**CVaR (Conditional Value at Risk)**: Average loss in worst X% of scenarios

**EM Algorithm**: Expectation-Maximization, iterative method for MLE

**Hamilton Filter**: Forward algorithm for filtered state probabilities

**Kim Smoother**: Backward algorithm for smoothed state probabilities

**Regime**: Hidden state representing market condition (Bull/Neutral/Bear)

**Transition Probability**: P(S_t = j | S_{t-1} = i), probability of switching regimes

**VaR (Value at Risk)**: Maximum loss at X% confidence level

**Viterbi**: Algorithm for most likely state sequence

**Walk-Forward Validation**: Rolling window backtesting with refitting

---

**End of Manual**

For questions or issues, please refer to:
- Project repository: d:\HMM_NVO
- Design documents: docs/plans/
- Test suite: tests/
