# TVTP-HMM Implementation Plan for NVO Regime Prediction

## Project Overview

**Project Name:** NVO Regime-Switching Prediction with Time-Varying Transition Probability Hidden Markov Model  
**Version:** 1.0  
**Date:** January 2026  
**Framework:** TVTP-HMM (Kim 1994, Diebold et al. 1994)

---

## Executive Summary

This plan outlines the implementation of a Time-Varying Transition Probability Hidden Markov Model (TVTP-HMM) to predict regime changes in Novo Nordisk (NVO) stock prices. Unlike classical HMMs with fixed transition matrices, TVTP-HMM allows transition probabilities to depend on observable covariates—enabling incorporation of market signals like VIX, sector performance (XLV), and competitor dynamics (LLY).

### Key Advantages for NVO

| Feature | Benefit for NVO |
|---------|-----------------|
| VIX integration | Captures market-wide risk sentiment affecting pharma |
| XLV sector signal | Healthcare sector rotation detection |
| LLY competitor tracking | GLP-1 market dynamics and competitive positioning |
| Volume indicators | Institutional activity detection |
| FDA calendar awareness | Binary event risk incorporation |

---

## 1. Theoretical Foundation

### 1.1 Classical HMM Limitation

In standard HMM, the transition matrix **A** is constant:

```
P(S_t = j | S_{t-1} = i) = a_ij    (constant)
```

This assumes regime-switching dynamics are stationary—problematic for NVO where:
- FDA decisions create regime shifts
- GLP-1 market news affects transition likelihood
- Macro volatility (VIX) influences healthcare sector rotation

### 1.2 TVTP-HMM Formulation

The transition probability becomes a function of observable covariates **Z_t**:

```
P(S_t = j | S_{t-1} = i, Z_t) = Λ(w_ij' Z_t)
```

Where:
- **Λ(·)** is the logistic/softmax function
- **w_ij** are learnable weight vectors
- **Z_t** contains covariates at time t

### 1.3 Key References

| Paper | Contribution |
|-------|--------------|
| Kim (1994) | Dynamic Linear Models with Markov-Switching |
| Diebold et al. (1994) | Regime switching with time-varying probabilities |
| Filardo (1994) | Business cycle turning points with leading indicators |
| Goldfeld & Quandt (1973) | Markov model for switching regressions |

---

## 2. System Architecture

### 2.1 High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         TVTP-HMM SYSTEM                             │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────┐  │
│  │  DATA LAYER  │───▶│ FEATURE ENG  │───▶│   MODEL LAYER        │  │
│  │              │    │              │    │                      │  │
│  │ • NVO OHLCV  │    │ • Returns    │    │ • Hamilton Filter    │  │
│  │ • VIX        │    │ • Volatility │    │ • TVTP Transitions   │  │
│  │ • XLV        │    │ • Momentum   │    │ • MLE Optimization   │  │
│  │ • LLY        │    │ • Relative   │    │ • Viterbi Decoding   │  │
│  │ • Volume     │    │   Strength   │    │                      │  │
│  └──────────────┘    └──────────────┘    └──────────────────────┘  │
│         │                   │                      │                │
│         ▼                   ▼                      ▼                │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │                    EVALUATION LAYER                           │  │
│  │  • Regime Classification Metrics (F1, Precision, Recall)     │  │
│  │  • Transition Prediction (AUC-ROC, Brier Score)              │  │
│  │  • Out-of-Sample Log-Likelihood                              │  │
│  │  • Economic Metrics (Sharpe, Drawdown)                       │  │
│  └──────────────────────────────────────────────────────────────┘  │
│                              │                                      │
│                              ▼                                      │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │                    PRODUCTION LAYER                           │  │
│  │  • Daily Regime Probability Dashboard                        │  │
│  │  • Regime Change Alert System                                │  │
│  │  • Scenario Analysis (What-if VIX spikes?)                   │  │
│  └──────────────────────────────────────────────────────────────┘  │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### 2.2 Directory Structure

```
nvo_regime_hmm/
├── README.md
├── pyproject.toml
├── requirements.txt
│
├── config/
│   ├── __init__.py
│   ├── settings.py              # Global configuration
│   └── model_config.yaml        # Model hyperparameters
│
├── data/
│   ├── __init__.py
│   ├── downloader.py            # Yahoo Finance / Alpha Vantage
│   ├── preprocessor.py          # Returns, normalization
│   └── feature_builder.py       # Covariate construction
│
├── models/
│   ├── __init__.py
│   ├── base_hmm.py              # Abstract base class
│   ├── classical_hmm.py         # Baseline Gaussian HMM
│   ├── tvtp_hmm.py              # Main TVTP-HMM implementation
│   ├── emissions.py             # Emission distributions
│   └── transitions.py           # TVTP transition module
│
├── inference/
│   ├── __init__.py
│   ├── hamilton_filter.py       # Forward algorithm with TVTP
│   ├── smoother.py              # Kim smoother
│   ├── viterbi.py               # Most likely state sequence
│   └── optimizer.py             # MLE via L-BFGS-B / JAX
│
├── evaluation/
│   ├── __init__.py
│   ├── metrics.py               # Classification & probabilistic
│   ├── backtester.py            # Rolling window evaluation
│   └── visualizer.py            # Regime plots, diagnostics
│
├── pipelines/
│   ├── __init__.py
│   ├── training_pipeline.py     # End-to-end training
│   ├── prediction_pipeline.py   # Daily inference
│   └── scenario_pipeline.py     # What-if analysis
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_analysis.ipynb
│   ├── 03_model_development.ipynb
│   ├── 04_evaluation.ipynb
│   └── 05_scenario_analysis.ipynb
│
├── tests/
│   ├── __init__.py
│   ├── test_data.py
│   ├── test_models.py
│   ├── test_inference.py
│   └── test_integration.py
│
└── scripts/
    ├── train.py                 # CLI training script
    ├── predict.py               # CLI prediction script
    └── backtest.py              # CLI backtesting script
```

---

## 3. Data Requirements

### 3.1 Primary Data Sources

| Symbol | Description | Source | Frequency |
|--------|-------------|--------|-----------|
| NVO | Novo Nordisk ADR | Yahoo Finance | Daily |
| ^VIX | CBOE Volatility Index | Yahoo Finance | Daily |
| XLV | Healthcare Select Sector SPDR | Yahoo Finance | Daily |
| LLY | Eli Lilly (GLP-1 competitor) | Yahoo Finance | Daily |
| ^GSPC | S&P 500 Index | Yahoo Finance | Daily |

### 3.2 Data Schema

```python
# Raw price data schema
raw_data = {
    'date': 'datetime64[ns]',      # Trading date
    'open': 'float64',             # Opening price
    'high': 'float64',             # High price
    'low': 'float64',              # Low price
    'close': 'float64',            # Closing price
    'adj_close': 'float64',        # Adjusted close (dividends/splits)
    'volume': 'int64'              # Trading volume
}

# Feature matrix schema (Z_t covariates)
feature_matrix = {
    'date': 'datetime64[ns]',
    'nvo_return': 'float64',       # Log return
    'nvo_volatility_20d': 'float64', # Realized volatility
    'vix_level': 'float64',        # VIX normalized
    'vix_change': 'float64',       # VIX % change
    'xlv_momentum': 'float64',     # Sector momentum
    'nvo_vs_xlv': 'float64',       # Relative strength
    'lly_correlation': 'float64',  # Rolling correlation with LLY
    'volume_ratio': 'float64',     # Volume vs 20-day MA
    'sp500_regime': 'int64'        # Market regime indicator
}
```

### 3.3 Historical Data Requirements

| Metric | Requirement | Rationale |
|--------|-------------|-----------|
| Minimum history | 5 years (2019-2024) | Capture COVID regime, GLP-1 boom |
| Training window | 3 years rolling | Balance stability vs adaptability |
| Test window | 1 year | Sufficient regime transitions |
| Update frequency | Weekly refit | Adapt to new data |

---

## 4. Feature Engineering

### 4.1 Covariate Categories

```
Z_t = [Market Risk | Sector Dynamics | Competitor Signal | Technical]
```

### 4.2 Feature Definitions

#### 4.2.1 Market Risk Features

```python
def compute_market_risk_features(vix: pd.Series, sp500: pd.Series) -> pd.DataFrame:
    """
    Market-wide risk indicators.
    """
    features = pd.DataFrame()
    
    # VIX level (z-scored)
    features['vix_zscore'] = (vix - vix.rolling(252).mean()) / vix.rolling(252).std()
    
    # VIX change (regime shift signal)
    features['vix_change_5d'] = vix.pct_change(5)
    
    # VIX term structure proxy (if available)
    # features['vix_contango'] = vix_futures_spread
    
    # S&P 500 drawdown (risk-off indicator)
    sp500_peak = sp500.rolling(252).max()
    features['sp500_drawdown'] = (sp500 - sp500_peak) / sp500_peak
    
    return features
```

#### 4.2.2 Sector Dynamics Features

```python
def compute_sector_features(nvo: pd.Series, xlv: pd.Series) -> pd.DataFrame:
    """
    Healthcare sector positioning.
    """
    features = pd.DataFrame()
    
    # XLV momentum (sector rotation signal)
    features['xlv_momentum_10d'] = xlv.pct_change(10)
    features['xlv_momentum_20d'] = xlv.pct_change(20)
    
    # NVO relative strength vs sector
    nvo_ret = nvo.pct_change(20)
    xlv_ret = xlv.pct_change(20)
    features['nvo_vs_xlv'] = nvo_ret - xlv_ret
    
    # Sector beta (rolling)
    features['nvo_xlv_beta'] = (
        nvo.pct_change().rolling(60).cov(xlv.pct_change()) /
        xlv.pct_change().rolling(60).var()
    )
    
    return features
```

#### 4.2.3 Competitor Signal Features

```python
def compute_competitor_features(nvo: pd.Series, lly: pd.Series) -> pd.DataFrame:
    """
    GLP-1 competitive dynamics (NVO vs LLY).
    """
    features = pd.DataFrame()
    
    # LLY relative performance (competitive pressure)
    features['lly_outperformance'] = lly.pct_change(20) - nvo.pct_change(20)
    
    # Rolling correlation (regime indicator)
    features['nvo_lly_corr_60d'] = (
        nvo.pct_change().rolling(60).corr(lly.pct_change())
    )
    
    # Correlation change (divergence signal)
    corr_60 = features['nvo_lly_corr_60d']
    features['corr_change'] = corr_60 - corr_60.shift(20)
    
    return features
```

#### 4.2.4 Technical Features

```python
def compute_technical_features(
    close: pd.Series, 
    volume: pd.Series,
    high: pd.Series,
    low: pd.Series
) -> pd.DataFrame:
    """
    Price/volume technicals for regime detection.
    """
    features = pd.DataFrame()
    
    # Realized volatility (Garman-Klass)
    log_hl = np.log(high / low) ** 2
    log_co = np.log(close / close.shift(1)) ** 2
    features['gk_volatility'] = np.sqrt(
        0.5 * log_hl.rolling(20).mean() - 
        (2 * np.log(2) - 1) * log_co.rolling(20).mean()
    ) * np.sqrt(252)
    
    # Volume ratio (institutional activity)
    vol_ma = volume.rolling(20).mean()
    features['volume_ratio'] = volume / vol_ma
    
    # ATR normalized
    tr = pd.concat([
        high - low,
        abs(high - close.shift(1)),
        abs(low - close.shift(1))
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    features['atr_normalized'] = atr / close
    
    return features
```

### 4.3 Feature Selection Strategy

```python
# Feature selection via regularization and importance
feature_selection_config = {
    'method': 'recursive_feature_elimination',
    'estimator': 'logistic_regression',  # For transition probability
    'n_features_to_select': 6,           # Avoid overfitting
    'cross_validation': 5,
    
    # Alternative: L1 regularization on transition weights
    'regularization': {
        'type': 'elastic_net',
        'alpha': 0.1,
        'l1_ratio': 0.5
    }
}

# Expected final feature set (based on domain knowledge)
final_features = [
    'vix_zscore',           # Market risk
    'xlv_momentum_20d',     # Sector rotation
    'nvo_vs_xlv',           # Relative strength
    'lly_outperformance',   # Competitive dynamics
    'gk_volatility',        # Own volatility
    'volume_ratio'          # Institutional activity
]
```

---

## 5. Model Implementation

### 5.1 TVTP-HMM Mathematical Specification

#### State Space
```
S_t ∈ {1: Bull/Low-Vol, 2: Bear/High-Vol}  (extendable to 3 states)
```

#### Emission Distribution
```
r_t | S_t = s ~ N(μ_s, σ_s²)

Where:
- r_t = log(P_t / P_{t-1})  (log return)
- μ_s = mean return in state s
- σ_s = volatility in state s
```

#### Time-Varying Transition Probability
```
P(S_t = j | S_{t-1} = i, Z_t) = exp(w_ij' Z_t) / Σ_k exp(w_ik' Z_t)

Where:
- Z_t = [1, z_1t, z_2t, ..., z_Kt]'  (includes intercept)
- w_ij = weight vector for transition i → j
- K = number of covariates
```

### 5.2 Core Implementation Classes

#### 5.2.1 Transition Module

```python
# models/transitions.py

import numpy as np
from scipy.special import softmax
from typing import Tuple

class TVTPTransition:
    """
    Time-Varying Transition Probability module.
    
    Implements: P(S_t = j | S_{t-1} = i, Z_t) = softmax(W[i] @ Z_t)[j]
    """
    
    def __init__(self, n_states: int, n_features: int):
        self.n_states = n_states
        self.n_features = n_features + 1  # +1 for intercept
        
        # Weight matrix: (n_states, n_states, n_features)
        # W[i, j, :] are weights for P(j | i, Z)
        self.W = np.zeros((n_states, n_states, self.n_features))
        
        # Initialize with slight diagonal preference
        for i in range(n_states):
            self.W[i, i, 0] = 2.0  # Intercept favors staying
    
    def _add_intercept(self, Z: np.ndarray) -> np.ndarray:
        """Add intercept column to covariate matrix."""
        if Z.ndim == 1:
            return np.concatenate([[1.0], Z])
        else:
            ones = np.ones((Z.shape[0], 1))
            return np.hstack([ones, Z])
    
    def get_transition_matrix(self, Z_t: np.ndarray) -> np.ndarray:
        """
        Compute transition matrix for given covariates.
        
        Args:
            Z_t: Covariate vector at time t (n_features,)
            
        Returns:
            A_t: Transition matrix (n_states, n_states)
        """
        Z_aug = self._add_intercept(Z_t)
        A_t = np.zeros((self.n_states, self.n_states))
        
        for i in range(self.n_states):
            logits = self.W[i] @ Z_aug  # (n_states,)
            A_t[i] = softmax(logits)
        
        return A_t
    
    def get_transition_prob(
        self, 
        from_state: int, 
        to_state: int, 
        Z_t: np.ndarray
    ) -> float:
        """Get specific transition probability."""
        A_t = self.get_transition_matrix(Z_t)
        return A_t[from_state, to_state]
    
    def get_params(self) -> np.ndarray:
        """Flatten parameters for optimization."""
        return self.W.flatten()
    
    def set_params(self, params: np.ndarray):
        """Set parameters from flattened array."""
        self.W = params.reshape(self.n_states, self.n_states, self.n_features)
    
    @property
    def n_params(self) -> int:
        """Number of free parameters."""
        return self.n_states * self.n_states * self.n_features
```

#### 5.2.2 Emission Module

```python
# models/emissions.py

import numpy as np
from scipy.stats import norm
from typing import Tuple

class GaussianEmission:
    """
    Gaussian emission distribution for HMM states.
    
    r_t | S_t = s ~ N(μ_s, σ_s²)
    """
    
    def __init__(self, n_states: int):
        self.n_states = n_states
        
        # Initialize with reasonable stock return parameters
        self.mu = np.array([0.001, -0.001])  # Bull positive, Bear negative
        self.sigma = np.array([0.01, 0.025])  # Bull low vol, Bear high vol
    
    def log_prob(self, x: float, state: int) -> float:
        """Log probability of observation given state."""
        return norm.logpdf(x, self.mu[state], self.sigma[state])
    
    def log_prob_all_states(self, x: float) -> np.ndarray:
        """Log probability for all states."""
        return np.array([
            self.log_prob(x, s) for s in range(self.n_states)
        ])
    
    def prob(self, x: float, state: int) -> float:
        """Probability (not log) of observation given state."""
        return norm.pdf(x, self.mu[state], self.sigma[state])
    
    def sample(self, state: int) -> float:
        """Sample from emission distribution."""
        return np.random.normal(self.mu[state], self.sigma[state])
    
    def update_from_posteriors(
        self, 
        observations: np.ndarray, 
        gamma: np.ndarray
    ):
        """
        M-step update for emission parameters.
        
        Args:
            observations: (T,) array of returns
            gamma: (T, n_states) posterior state probabilities
        """
        for s in range(self.n_states):
            weights = gamma[:, s]
            total_weight = weights.sum()
            
            # Weighted mean
            self.mu[s] = (weights * observations).sum() / total_weight
            
            # Weighted std
            sq_diff = (observations - self.mu[s]) ** 2
            self.sigma[s] = np.sqrt((weights * sq_diff).sum() / total_weight)
            
            # Ensure minimum variance
            self.sigma[s] = max(self.sigma[s], 1e-6)
    
    def get_params(self) -> np.ndarray:
        """Flatten parameters for optimization."""
        return np.concatenate([self.mu, np.log(self.sigma)])  # Log-transform sigma
    
    def set_params(self, params: np.ndarray):
        """Set parameters from flattened array."""
        self.mu = params[:self.n_states]
        self.sigma = np.exp(params[self.n_states:])  # Inverse log-transform
    
    @property
    def n_params(self) -> int:
        return 2 * self.n_states
```

#### 5.2.3 Main TVTP-HMM Model

```python
# models/tvtp_hmm.py

import numpy as np
from typing import Tuple, Dict, Optional
from scipy.optimize import minimize
from .transitions import TVTPTransition
from .emissions import GaussianEmission

class TVTPHMM:
    """
    Time-Varying Transition Probability Hidden Markov Model.
    
    Key innovation: Transition probabilities depend on observable covariates,
    enabling incorporation of VIX, sector signals, and competitor dynamics.
    """
    
    def __init__(
        self, 
        n_states: int = 2, 
        n_features: int = 6,
        random_state: int = 42
    ):
        self.n_states = n_states
        self.n_features = n_features
        self.random_state = random_state
        
        # Initialize components
        self.transitions = TVTPTransition(n_states, n_features)
        self.emissions = GaussianEmission(n_states)
        
        # Initial state distribution (learnable)
        self.pi = np.ones(n_states) / n_states
        
        # Fitting metadata
        self.is_fitted = False
        self.log_likelihood_ = None
        self.aic_ = None
        self.bic_ = None
        self.n_iter_ = 0
    
    def _hamilton_filter(
        self, 
        returns: np.ndarray, 
        covariates: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Hamilton filter: Forward algorithm with time-varying transitions.
        
        Args:
            returns: (T,) array of log returns
            covariates: (T, n_features) covariate matrix
            
        Returns:
            xi: (T, n_states) filtered state probabilities P(S_t | y_1:t)
            log_likelihood: scalar log-likelihood
        """
        T = len(returns)
        xi = np.zeros((T, self.n_states))
        log_likelihood = 0.0
        
        # Initialize: P(S_1 | y_1) ∝ P(y_1 | S_1) * P(S_1)
        for s in range(self.n_states):
            xi[0, s] = self.pi[s] * self.emissions.prob(returns[0], s)
        
        # Normalize and accumulate likelihood
        c0 = xi[0].sum()
        xi[0] /= c0
        log_likelihood += np.log(c0)
        
        # Forward recursion
        for t in range(1, T):
            # Get time-varying transition matrix
            A_t = self.transitions.get_transition_matrix(covariates[t])
            
            # Predict: P(S_t | y_1:t-1) = Σ_i P(S_t | S_{t-1}=i) * P(S_{t-1}=i | y_1:t-1)
            predicted = xi[t-1] @ A_t
            
            # Update: P(S_t | y_1:t) ∝ P(y_t | S_t) * P(S_t | y_1:t-1)
            for s in range(self.n_states):
                xi[t, s] = self.emissions.prob(returns[t], s) * predicted[s]
            
            # Normalize
            ct = xi[t].sum()
            if ct > 0:
                xi[t] /= ct
                log_likelihood += np.log(ct)
            else:
                # Numerical underflow protection
                xi[t] = 1.0 / self.n_states
                log_likelihood += -100  # Penalty
        
        return xi, log_likelihood
    
    def _kim_smoother(
        self, 
        returns: np.ndarray, 
        covariates: np.ndarray,
        xi: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Kim smoother: Backward pass for smoothed probabilities.
        
        Args:
            returns: (T,) observations
            covariates: (T, n_features) covariates
            xi: (T, n_states) filtered probabilities
            
        Returns:
            gamma: (T, n_states) smoothed probabilities P(S_t | y_1:T)
            xi_joint: (T-1, n_states, n_states) joint smoothed P(S_t, S_{t+1} | y_1:T)
        """
        T = len(returns)
        gamma = np.zeros((T, self.n_states))
        xi_joint = np.zeros((T-1, self.n_states, self.n_states))
        
        # Initialize: last time step
        gamma[-1] = xi[-1]
        
        # Backward recursion
        for t in range(T-2, -1, -1):
            A_t1 = self.transitions.get_transition_matrix(covariates[t+1])
            
            for i in range(self.n_states):
                for j in range(self.n_states):
                    # P(S_t=i, S_{t+1}=j | y_1:T)
                    predicted_j = (xi[t] @ A_t1[:, j])
                    if predicted_j > 0:
                        xi_joint[t, i, j] = (
                            xi[t, i] * A_t1[i, j] * gamma[t+1, j] / predicted_j
                        )
                
                # P(S_t=i | y_1:T)
                gamma[t, i] = xi_joint[t, i, :].sum()
        
        return gamma, xi_joint
    
    def _compute_gradients(
        self,
        returns: np.ndarray,
        covariates: np.ndarray,
        gamma: np.ndarray,
        xi_joint: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """
        Compute gradients for optimization.
        
        Uses score function for transition weights.
        """
        T = len(returns)
        grad_W = np.zeros_like(self.transitions.W)
        
        for t in range(T-1):
            Z_aug = self.transitions._add_intercept(covariates[t+1])
            A_t1 = self.transitions.get_transition_matrix(covariates[t+1])
            
            for i in range(self.n_states):
                for j in range(self.n_states):
                    # Gradient of log P(S_{t+1}=j | S_t=i, Z_{t+1})
                    # = Z * (I(j) - A[i,j])
                    indicator = 1.0 if xi_joint[t, i, j] > 0.1 else 0.0
                    grad_W[i, j, :] += (
                        xi_joint[t, i, :].sum() * 
                        Z_aug * (indicator - A_t1[i, j])
                    )
        
        return {'W': grad_W}
    
    def fit(
        self,
        returns: np.ndarray,
        covariates: np.ndarray,
        max_iter: int = 100,
        tol: float = 1e-6,
        method: str = 'em',
        verbose: bool = True
    ) -> 'TVTPHMM':
        """
        Fit TVTP-HMM via EM algorithm or direct MLE.
        
        Args:
            returns: (T,) array of log returns
            covariates: (T, n_features) covariate matrix
            max_iter: Maximum iterations
            tol: Convergence tolerance
            method: 'em' for EM algorithm, 'mle' for direct optimization
            verbose: Print progress
            
        Returns:
            self: Fitted model
        """
        np.random.seed(self.random_state)
        T = len(returns)
        
        if method == 'em':
            return self._fit_em(returns, covariates, max_iter, tol, verbose)
        else:
            return self._fit_mle(returns, covariates, max_iter, tol, verbose)
    
    def _fit_em(
        self,
        returns: np.ndarray,
        covariates: np.ndarray,
        max_iter: int,
        tol: float,
        verbose: bool
    ) -> 'TVTPHMM':
        """EM algorithm for TVTP-HMM."""
        prev_ll = -np.inf
        
        for iteration in range(max_iter):
            # E-step: Compute posteriors
            xi, log_likelihood = self._hamilton_filter(returns, covariates)
            gamma, xi_joint = self._kim_smoother(returns, covariates, xi)
            
            # Check convergence
            if abs(log_likelihood - prev_ll) < tol:
                if verbose:
                    print(f"Converged at iteration {iteration}")
                break
            prev_ll = log_likelihood
            
            # M-step: Update emission parameters
            self.emissions.update_from_posteriors(returns, gamma)
            
            # M-step: Update transition weights (gradient step)
            grads = self._compute_gradients(returns, covariates, gamma, xi_joint)
            self.transitions.W += 0.01 * grads['W']  # Learning rate
            
            # M-step: Update initial distribution
            self.pi = gamma[0] / gamma[0].sum()
            
            if verbose and iteration % 10 == 0:
                print(f"Iteration {iteration}: LL = {log_likelihood:.4f}")
        
        # Store results
        self.log_likelihood_ = log_likelihood
        self.n_iter_ = iteration + 1
        self._compute_information_criteria(returns)
        self.is_fitted = True
        
        return self
    
    def _fit_mle(
        self,
        returns: np.ndarray,
        covariates: np.ndarray,
        max_iter: int,
        tol: float,
        verbose: bool
    ) -> 'TVTPHMM':
        """Direct MLE via numerical optimization."""
        
        def neg_log_likelihood(params):
            self._set_all_params(params)
            _, ll = self._hamilton_filter(returns, covariates)
            return -ll
        
        initial_params = self._get_all_params()
        
        result = minimize(
            neg_log_likelihood,
            initial_params,
            method='L-BFGS-B',
            options={'maxiter': max_iter, 'disp': verbose}
        )
        
        self._set_all_params(result.x)
        self.log_likelihood_ = -result.fun
        self.n_iter_ = result.nit
        self._compute_information_criteria(returns)
        self.is_fitted = True
        
        return self
    
    def _get_all_params(self) -> np.ndarray:
        """Get all parameters as flat array."""
        return np.concatenate([
            self.transitions.get_params(),
            self.emissions.get_params(),
            self.pi
        ])
    
    def _set_all_params(self, params: np.ndarray):
        """Set all parameters from flat array."""
        n_trans = self.transitions.n_params
        n_emit = self.emissions.n_params
        
        self.transitions.set_params(params[:n_trans])
        self.emissions.set_params(params[n_trans:n_trans+n_emit])
        self.pi = params[n_trans+n_emit:]
        self.pi = np.exp(self.pi) / np.exp(self.pi).sum()  # Softmax
    
    def _compute_information_criteria(self, returns: np.ndarray):
        """Compute AIC and BIC."""
        T = len(returns)
        k = self.transitions.n_params + self.emissions.n_params + self.n_states
        
        self.aic_ = 2 * k - 2 * self.log_likelihood_
        self.bic_ = k * np.log(T) - 2 * self.log_likelihood_
    
    def predict_proba(
        self, 
        returns: np.ndarray, 
        covariates: np.ndarray
    ) -> np.ndarray:
        """
        Predict regime probabilities.
        
        Returns:
            (T, n_states) filtered state probabilities
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")
        
        xi, _ = self._hamilton_filter(returns, covariates)
        return xi
    
    def predict(
        self, 
        returns: np.ndarray, 
        covariates: np.ndarray
    ) -> np.ndarray:
        """
        Predict most likely regime at each time.
        
        Returns:
            (T,) array of predicted states
        """
        proba = self.predict_proba(returns, covariates)
        return np.argmax(proba, axis=1)
    
    def predict_transition_probability(
        self,
        returns: np.ndarray,
        covariates: np.ndarray,
        future_covariates: np.ndarray
    ) -> float:
        """
        Predict probability of regime change at next time step.
        
        Key advantage of TVTP: Can incorporate future covariate scenarios.
        
        Args:
            returns: Historical returns
            covariates: Historical covariates
            future_covariates: Covariates for next period (e.g., VIX forecast)
            
        Returns:
            P(S_{t+1} != S_t | y_1:t, Z_{t+1})
        """
        # Get current state probabilities
        xi = self.predict_proba(returns, covariates)
        current_probs = xi[-1]
        
        # Get transition matrix for future covariates
        A_future = self.transitions.get_transition_matrix(future_covariates)
        
        # P(regime change) = Σ_i P(S_t=i) * P(S_{t+1}!=i | S_t=i)
        p_change = 0.0
        for i in range(self.n_states):
            p_stay = A_future[i, i]
            p_change += current_probs[i] * (1 - p_stay)
        
        return p_change
    
    def scenario_analysis(
        self,
        returns: np.ndarray,
        covariates: np.ndarray,
        scenarios: Dict[str, np.ndarray]
    ) -> Dict[str, float]:
        """
        What-if analysis for different covariate scenarios.
        
        Example scenarios:
        - 'vix_spike': VIX increases to 30
        - 'sector_rotation': XLV momentum turns negative
        - 'competitor_outperform': LLY gains 10%
        
        Returns:
            Dictionary of scenario -> regime change probability
        """
        results = {}
        
        for scenario_name, future_cov in scenarios.items():
            p_change = self.predict_transition_probability(
                returns, covariates, future_cov
            )
            results[scenario_name] = p_change
        
        return results
```

---

## 6. Inference Engine

### 6.1 Hamilton Filter Implementation

```python
# inference/hamilton_filter.py

import numpy as np
from typing import Tuple
import numba

@numba.jit(nopython=True)
def hamilton_filter_numba(
    returns: np.ndarray,
    covariates: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    W: np.ndarray,
    pi: np.ndarray,
    n_states: int
) -> Tuple[np.ndarray, float]:
    """
    Numba-accelerated Hamilton filter for production speed.
    """
    T = len(returns)
    xi = np.zeros((T, n_states))
    log_likelihood = 0.0
    
    # Gaussian PDF
    def norm_pdf(x, mu, sigma):
        return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
    
    # Softmax for transition
    def softmax(x):
        exp_x = np.exp(x - np.max(x))
        return exp_x / exp_x.sum()
    
    # Initialize
    for s in range(n_states):
        xi[0, s] = pi[s] * norm_pdf(returns[0], mu[s], sigma[s])
    c0 = xi[0].sum()
    xi[0] /= c0
    log_likelihood += np.log(c0)
    
    # Forward pass
    for t in range(1, T):
        # Build transition matrix
        Z = np.concatenate((np.array([1.0]), covariates[t]))
        A_t = np.zeros((n_states, n_states))
        for i in range(n_states):
            logits = W[i] @ Z
            A_t[i] = softmax(logits)
        
        # Predict and update
        predicted = xi[t-1] @ A_t
        for s in range(n_states):
            xi[t, s] = norm_pdf(returns[t], mu[s], sigma[s]) * predicted[s]
        
        ct = xi[t].sum()
        if ct > 1e-300:
            xi[t] /= ct
            log_likelihood += np.log(ct)
    
    return xi, log_likelihood
```

### 6.2 Viterbi Decoding

```python
# inference/viterbi.py

import numpy as np
from typing import Tuple

def viterbi_tvtp(
    returns: np.ndarray,
    covariates: np.ndarray,
    model: 'TVTPHMM'
) -> Tuple[np.ndarray, float]:
    """
    Viterbi algorithm for most likely state sequence.
    
    Returns:
        states: (T,) most likely state sequence
        log_prob: Log probability of most likely path
    """
    T = len(returns)
    n_states = model.n_states
    
    # Viterbi variables (log space)
    delta = np.zeros((T, n_states))
    psi = np.zeros((T, n_states), dtype=int)
    
    # Initialize
    for s in range(n_states):
        delta[0, s] = (
            np.log(model.pi[s]) + 
            model.emissions.log_prob(returns[0], s)
        )
    
    # Forward pass
    for t in range(1, T):
        A_t = model.transitions.get_transition_matrix(covariates[t])
        log_A_t = np.log(A_t + 1e-300)
        
        for j in range(n_states):
            candidates = delta[t-1] + log_A_t[:, j]
            psi[t, j] = np.argmax(candidates)
            delta[t, j] = (
                candidates[psi[t, j]] + 
                model.emissions.log_prob(returns[t], j)
            )
    
    # Backtrack
    states = np.zeros(T, dtype=int)
    states[-1] = np.argmax(delta[-1])
    log_prob = delta[-1, states[-1]]
    
    for t in range(T-2, -1, -1):
        states[t] = psi[t+1, states[t+1]]
    
    return states, log_prob
```

---

## 7. Evaluation Framework

### 7.1 Evaluation Metrics

```python
# evaluation/metrics.py

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, brier_score_loss, log_loss
)
from typing import Dict, Tuple

class RegimeMetrics:
    """
    Comprehensive evaluation metrics for regime prediction.
    """
    
    @staticmethod
    def classification_metrics(
        y_true: np.ndarray, 
        y_pred: np.ndarray,
        y_proba: np.ndarray = None
    ) -> Dict[str, float]:
        """
        Standard classification metrics.
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted'),
            'recall': recall_score(y_true, y_pred, average='weighted'),
            'f1': f1_score(y_true, y_pred, average='weighted')
        }
        
        if y_proba is not None:
            metrics['auc_roc'] = roc_auc_score(
                y_true, y_proba[:, 1], 
                multi_class='ovr'
            )
            metrics['log_loss'] = log_loss(y_true, y_proba)
        
        return metrics
    
    @staticmethod
    def transition_metrics(
        actual_transitions: np.ndarray,
        predicted_probs: np.ndarray,
        threshold: float = 0.5
    ) -> Dict[str, float]:
        """
        Metrics for regime CHANGE prediction.
        
        actual_transitions: Binary (1 if regime changed, 0 otherwise)
        predicted_probs: P(regime change) predictions
        """
        predicted = (predicted_probs > threshold).astype(int)
        
        return {
            'transition_accuracy': accuracy_score(actual_transitions, predicted),
            'transition_precision': precision_score(
                actual_transitions, predicted, zero_division=0
            ),
            'transition_recall': recall_score(
                actual_transitions, predicted, zero_division=0
            ),
            'transition_f1': f1_score(
                actual_transitions, predicted, zero_division=0
            ),
            'transition_auc': roc_auc_score(actual_transitions, predicted_probs),
            'brier_score': brier_score_loss(actual_transitions, predicted_probs)
        }
    
    @staticmethod
    def economic_metrics(
        returns: np.ndarray,
        regime_probs: np.ndarray,
        strategy: str = 'regime_timing'
    ) -> Dict[str, float]:
        """
        Economic performance metrics.
        
        Strategy: Long in bull regime, cash/short in bear regime.
        """
        # Simple regime-timing strategy
        bull_prob = regime_probs[:, 0]  # Assuming state 0 is bull
        positions = np.where(bull_prob > 0.5, 1, -0.5)  # Long/short
        
        strategy_returns = positions[:-1] * returns[1:]
        
        # Metrics
        total_return = (1 + strategy_returns).prod() - 1
        annualized_return = (1 + total_return) ** (252 / len(strategy_returns)) - 1
        volatility = strategy_returns.std() * np.sqrt(252)
        sharpe = annualized_return / volatility if volatility > 0 else 0
        
        # Drawdown
        cumulative = (1 + strategy_returns).cumprod()
        running_max = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min()
        
        return {
            'total_return': total_return,
            'annualized_return': annualized_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe,
            'max_drawdown': max_drawdown,
            'win_rate': (strategy_returns > 0).mean()
        }
```

### 7.2 Backtesting Framework

```python
# evaluation/backtester.py

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from dataclasses import dataclass

@dataclass
class BacktestConfig:
    """Configuration for rolling window backtest."""
    train_window: int = 756  # 3 years
    test_window: int = 21    # 1 month
    step_size: int = 21      # Monthly refit
    min_train_size: int = 504  # 2 years minimum

class RollingBacktester:
    """
    Walk-forward validation for TVTP-HMM.
    """
    
    def __init__(self, model_class, config: BacktestConfig):
        self.model_class = model_class
        self.config = config
        self.results = []
    
    def run(
        self,
        returns: np.ndarray,
        covariates: np.ndarray,
        dates: np.ndarray,
        model_kwargs: Dict = None
    ) -> pd.DataFrame:
        """
        Run rolling window backtest.
        
        Returns:
            DataFrame with predictions and actuals for each test period
        """
        T = len(returns)
        model_kwargs = model_kwargs or {}
        
        all_predictions = []
        
        # Rolling windows
        for start in range(0, T - self.config.train_window - self.config.test_window, 
                          self.config.step_size):
            
            train_end = start + self.config.train_window
            test_end = min(train_end + self.config.test_window, T)
            
            # Split data
            train_returns = returns[start:train_end]
            train_cov = covariates[start:train_end]
            test_returns = returns[train_end:test_end]
            test_cov = covariates[train_end:test_end]
            
            # Fit model
            model = self.model_class(**model_kwargs)
            model.fit(train_returns, train_cov, verbose=False)
            
            # Predict on test set
            # Need to include last train observation for filtering
            full_returns = np.concatenate([train_returns[-50:], test_returns])
            full_cov = np.concatenate([train_cov[-50:], test_cov])
            
            proba = model.predict_proba(full_returns, full_cov)
            test_proba = proba[-len(test_returns):]
            test_pred = np.argmax(test_proba, axis=1)
            
            # Store results
            for i, (date, ret, pred, prob) in enumerate(zip(
                dates[train_end:test_end],
                test_returns,
                test_pred,
                test_proba
            )):
                all_predictions.append({
                    'date': date,
                    'return': ret,
                    'predicted_regime': pred,
                    'prob_bull': prob[0],
                    'prob_bear': prob[1],
                    'train_end': dates[train_end],
                    'log_likelihood': model.log_likelihood_,
                    'aic': model.aic_,
                    'bic': model.bic_
                })
        
        return pd.DataFrame(all_predictions)
    
    def compute_summary_metrics(
        self, 
        results_df: pd.DataFrame,
        true_regimes: np.ndarray = None
    ) -> Dict[str, float]:
        """
        Compute summary metrics across all test periods.
        """
        from .metrics import RegimeMetrics
        
        metrics = {}
        
        # Economic metrics
        econ = RegimeMetrics.economic_metrics(
            results_df['return'].values,
            results_df[['prob_bull', 'prob_bear']].values
        )
        metrics.update(econ)
        
        # If true regimes available, compute classification metrics
        if true_regimes is not None:
            class_metrics = RegimeMetrics.classification_metrics(
                true_regimes,
                results_df['predicted_regime'].values,
                results_df[['prob_bull', 'prob_bear']].values
            )
            metrics.update(class_metrics)
        
        # Model stability
        metrics['ll_mean'] = results_df['log_likelihood'].mean()
        metrics['ll_std'] = results_df['log_likelihood'].std()
        metrics['aic_mean'] = results_df['aic'].mean()
        
        return metrics
```

---

## 8. Production Pipeline

### 8.1 Training Pipeline

```python
# pipelines/training_pipeline.py

import pandas as pd
import numpy as np
from typing import Dict, Tuple
import joblib
from datetime import datetime

class TrainingPipeline:
    """
    End-to-end training pipeline for TVTP-HMM.
    """
    
    def __init__(self, config: Dict):
        self.config = config
        self.data_processor = None
        self.feature_builder = None
        self.model = None
    
    def run(
        self,
        start_date: str,
        end_date: str,
        save_path: str = None
    ) -> Dict:
        """
        Execute full training pipeline.
        
        Returns:
            Dictionary with model, metrics, and artifacts
        """
        # Step 1: Data acquisition
        print("Step 1: Downloading data...")
        raw_data = self._download_data(start_date, end_date)
        
        # Step 2: Feature engineering
        print("Step 2: Building features...")
        returns, covariates, dates = self._build_features(raw_data)
        
        # Step 3: Model selection (state count)
        print("Step 3: Selecting number of states...")
        best_n_states = self._select_states(returns, covariates)
        
        # Step 4: Model training
        print(f"Step 4: Training {best_n_states}-state TVTP-HMM...")
        self.model = TVTPHMM(
            n_states=best_n_states,
            n_features=covariates.shape[1]
        )
        self.model.fit(returns, covariates, verbose=True)
        
        # Step 5: Evaluation
        print("Step 5: Evaluating model...")
        metrics = self._evaluate(returns, covariates, dates)
        
        # Step 6: Save artifacts
        if save_path:
            print(f"Step 6: Saving to {save_path}...")
            self._save_artifacts(save_path, returns, covariates, dates, metrics)
        
        return {
            'model': self.model,
            'metrics': metrics,
            'n_states': best_n_states,
            'feature_names': self.config['features']
        }
    
    def _download_data(self, start_date: str, end_date: str) -> Dict[str, pd.DataFrame]:
        """Download all required data."""
        import yfinance as yf
        
        symbols = ['NVO', '^VIX', 'XLV', 'LLY', '^GSPC']
        data = {}
        
        for symbol in symbols:
            df = yf.download(symbol, start=start_date, end=end_date)
            data[symbol] = df
        
        return data
    
    def _build_features(
        self, 
        raw_data: Dict[str, pd.DataFrame]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build feature matrix from raw data."""
        # Align all data on NVO trading days
        nvo = raw_data['NVO']['Adj Close']
        vix = raw_data['^VIX']['Adj Close'].reindex(nvo.index).ffill()
        xlv = raw_data['XLV']['Adj Close'].reindex(nvo.index).ffill()
        lly = raw_data['LLY']['Adj Close'].reindex(nvo.index).ffill()
        sp500 = raw_data['^GSPC']['Adj Close'].reindex(nvo.index).ffill()
        volume = raw_data['NVO']['Volume']
        
        # Compute returns
        returns = np.log(nvo / nvo.shift(1)).dropna().values
        
        # Build covariate matrix
        features = pd.DataFrame(index=nvo.index)
        
        # VIX features
        features['vix_zscore'] = (vix - vix.rolling(252).mean()) / vix.rolling(252).std()
        features['vix_change_5d'] = vix.pct_change(5)
        
        # Sector features
        features['xlv_momentum_20d'] = xlv.pct_change(20)
        features['nvo_vs_xlv'] = nvo.pct_change(20) - xlv.pct_change(20)
        
        # Competitor features
        features['lly_outperformance'] = lly.pct_change(20) - nvo.pct_change(20)
        
        # Volume features
        features['volume_ratio'] = volume / volume.rolling(20).mean()
        
        # Drop NaN and align
        features = features.dropna()
        aligned_dates = features.index
        returns = np.log(nvo / nvo.shift(1)).loc[aligned_dates].values
        covariates = features.values
        dates = aligned_dates.values
        
        return returns, covariates, dates
    
    def _select_states(
        self, 
        returns: np.ndarray, 
        covariates: np.ndarray
    ) -> int:
        """Select optimal number of states via BIC."""
        bic_scores = {}
        
        for n_states in [2, 3]:
            model = TVTPHMM(n_states=n_states, n_features=covariates.shape[1])
            model.fit(returns, covariates, verbose=False)
            bic_scores[n_states] = model.bic_
            print(f"  {n_states} states: BIC = {model.bic_:.2f}")
        
        return min(bic_scores, key=bic_scores.get)
    
    def _evaluate(
        self,
        returns: np.ndarray,
        covariates: np.ndarray,
        dates: np.ndarray
    ) -> Dict:
        """Run backtesting evaluation."""
        config = BacktestConfig()
        backtester = RollingBacktester(TVTPHMM, config)
        
        results_df = backtester.run(
            returns, covariates, dates,
            model_kwargs={'n_states': self.model.n_states, 
                         'n_features': covariates.shape[1]}
        )
        
        metrics = backtester.compute_summary_metrics(results_df)
        
        return {
            'backtest_results': results_df,
            'summary_metrics': metrics
        }
    
    def _save_artifacts(
        self,
        save_path: str,
        returns: np.ndarray,
        covariates: np.ndarray,
        dates: np.ndarray,
        metrics: Dict
    ):
        """Save model and artifacts."""
        import os
        os.makedirs(save_path, exist_ok=True)
        
        # Save model
        joblib.dump(self.model, f"{save_path}/tvtp_hmm_model.pkl")
        
        # Save metrics
        pd.DataFrame([metrics['summary_metrics']]).to_csv(
            f"{save_path}/metrics.csv", index=False
        )
        
        # Save backtest results
        metrics['backtest_results'].to_csv(
            f"{save_path}/backtest_results.csv", index=False
        )
```

### 8.2 Prediction Pipeline

```python
# pipelines/prediction_pipeline.py

import pandas as pd
import numpy as np
from typing import Dict
import joblib

class PredictionPipeline:
    """
    Daily prediction pipeline for production use.
    """
    
    def __init__(self, model_path: str):
        self.model = joblib.load(f"{model_path}/tvtp_hmm_model.pkl")
        self.feature_config = self._load_feature_config(model_path)
    
    def predict_today(
        self,
        lookback_days: int = 100
    ) -> Dict:
        """
        Generate today's regime prediction.
        
        Returns:
            Dictionary with regime probabilities and signals
        """
        # Get recent data
        raw_data = self._get_recent_data(lookback_days)
        returns, covariates, dates = self._build_features(raw_data)
        
        # Get regime probabilities
        proba = self.model.predict_proba(returns, covariates)
        current_proba = proba[-1]
        
        # Predict regime change probability
        # Use current covariates as proxy for tomorrow
        p_change = self.model.predict_transition_probability(
            returns, covariates, covariates[-1]
        )
        
        return {
            'date': dates[-1],
            'current_regime': np.argmax(current_proba),
            'regime_name': 'Bull' if np.argmax(current_proba) == 0 else 'Bear',
            'bull_probability': current_proba[0],
            'bear_probability': current_proba[1],
            'regime_change_probability': p_change,
            'signal': self._generate_signal(current_proba, p_change)
        }
    
    def scenario_analysis(
        self,
        vix_scenarios: List[float],
        lookback_days: int = 100
    ) -> pd.DataFrame:
        """
        What-if analysis for different VIX levels.
        """
        raw_data = self._get_recent_data(lookback_days)
        returns, covariates, dates = self._build_features(raw_data)
        
        results = []
        for vix_level in vix_scenarios:
            # Create modified covariate with different VIX
            modified_cov = covariates[-1].copy()
            modified_cov[0] = (vix_level - 20) / 10  # Normalize
            
            p_change = self.model.predict_transition_probability(
                returns, covariates, modified_cov
            )
            
            results.append({
                'vix_level': vix_level,
                'regime_change_prob': p_change
            })
        
        return pd.DataFrame(results)
    
    def _generate_signal(
        self, 
        proba: np.ndarray, 
        p_change: float
    ) -> str:
        """Generate trading signal from probabilities."""
        bull_prob = proba[0]
        
        if bull_prob > 0.7 and p_change < 0.2:
            return 'STRONG_BULL'
        elif bull_prob > 0.5 and p_change < 0.3:
            return 'BULL'
        elif bull_prob < 0.3 and p_change < 0.2:
            return 'STRONG_BEAR'
        elif bull_prob < 0.5 and p_change < 0.3:
            return 'BEAR'
        else:
            return 'UNCERTAIN'
```

---

## 9. Implementation Timeline

### Phase 1: Foundation (Week 1-2)

| Task | Description | Deliverable |
|------|-------------|-------------|
| 1.1 | Project setup, environment configuration | `pyproject.toml`, Docker |
| 1.2 | Data pipeline implementation | `data/downloader.py` |
| 1.3 | Feature engineering module | `data/feature_builder.py` |
| 1.4 | Classical HMM baseline | `models/classical_hmm.py` |

### Phase 2: Core Model (Week 3-4)

| Task | Description | Deliverable |
|------|-------------|-------------|
| 2.1 | TVTP transition module | `models/transitions.py` |
| 2.2 | Hamilton filter implementation | `inference/hamilton_filter.py` |
| 2.3 | MLE optimizer (EM + L-BFGS-B) | `inference/optimizer.py` |
| 2.4 | Full TVTP-HMM class | `models/tvtp_hmm.py` |

### Phase 3: Evaluation (Week 5-6)

| Task | Description | Deliverable |
|------|-------------|-------------|
| 3.1 | Evaluation metrics | `evaluation/metrics.py` |
| 3.2 | Rolling backtest framework | `evaluation/backtester.py` |
| 3.3 | Visualization suite | `evaluation/visualizer.py` |
| 3.4 | Model selection (state count) | Notebook + analysis |

### Phase 4: Production (Week 7-8)

| Task | Description | Deliverable |
|------|-------------|-------------|
| 4.1 | Training pipeline | `pipelines/training_pipeline.py` |
| 4.2 | Prediction pipeline | `pipelines/prediction_pipeline.py` |
| 4.3 | Scenario analysis tools | `pipelines/scenario_pipeline.py` |
| 4.4 | Documentation + testing | Tests, README |

---

## 10. Risk Mitigation

### 10.1 Technical Risks

| Risk | Impact | Mitigation |
|------|--------|------------|
| Numerical instability | Model fails | Log-space computations, gradient clipping |
| Overfitting | Poor OOS performance | Regularization, feature selection, cross-validation |
| Label switching | Inconsistent regimes | Ordered means, post-hoc alignment |
| Local optima | Suboptimal fit | Multiple initializations, global optimizers |

### 10.2 Data Risks

| Risk | Impact | Mitigation |
|------|--------|------------|
| Look-ahead bias | Inflated backtest | Strict train/test separation |
| Survivorship bias | Unrealistic signals | N/A for NVO (still trading) |
| Data quality | Errors propagate | Validation checks, multiple sources |

### 10.3 Model Risks

| Risk | Impact | Mitigation |
|------|--------|------------|
| Regime misspecification | Wrong signals | BIC-based selection, domain validation |
| Non-stationarity | Model drift | Rolling refit, regime monitoring |
| Black swan events | Model breakdown | Stress testing, circuit breakers |

---

## 11. Success Criteria

### 11.1 Minimum Viable Model

| Metric | Target | Rationale |
|--------|--------|-----------|
| Regime classification accuracy | > 60% | Better than random |
| Log-likelihood improvement vs baseline | > 5% | TVTP adds value |
| Sharpe ratio (backtest) | > 0.5 | Risk-adjusted performance |
| Max drawdown | < 30% | Risk control |

### 11.2 Production-Ready Model

| Metric | Target | Rationale |
|--------|--------|-----------|
| Regime classification accuracy | > 70% | Actionable signals |
| Transition prediction AUC | > 0.65 | Regime change detection |
| Sharpe ratio (backtest) | > 1.0 | Institutional-grade |
| Model stability (LL std) | < 5% | Consistent performance |

---

## 12. Next Steps

1. **Immediate**: Set up project repository with directory structure
2. **Day 1-2**: Implement data pipeline and verify NVO/VIX/XLV/LLY data quality
3. **Day 3-5**: Build classical HMM baseline and establish benchmark metrics
4. **Week 2**: Implement TVTP transition module and Hamilton filter
5. **Week 3**: Full model integration and initial evaluation

---

## Appendix A: Key References

1. Kim, C. (1994). Dynamic Linear Models with Markov-Switching. *Journal of Econometrics*, 60, 1-22.
2. Hamilton, J. (1989). A New Approach to the Economic Analysis of Nonstationary Time Series. *Econometrica*, 57, 357-384.
3. Diebold, F., Lee, J., & Weinbach, G. (1994). Regime switching with time-varying transition probabilities. *Business Cycles: Durations, Dynamics, and Forecasting*.
4. Filardo, A. (1994). Business-cycle phases and their transitional dynamics. *Journal of Business & Economic Statistics*, 12(3), 299-308.

---

*Document Version: 1.0*  
*Last Updated: January 2026*
