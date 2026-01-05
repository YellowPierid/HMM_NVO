# Monte Carlo Simulation Design - TVTP-HMM Scenario Generation

**Date**: 2026-01-04
**Phase**: 4.3
**Status**: Design Complete

---

## Overview

This document specifies the design for a Monte Carlo simulation module that generates forward-looking scenarios from fitted TVTP-HMM models. The simulator produces regime-aware risk metrics for portfolio stress testing and scenario analysis.

**Key Requirements:**
- Generate 1000 scenarios in <5 seconds (per progress.md)
- Forward-looking simulation with covariate evolution
- Regime-aware risk metrics (VaR, CVaR, transition probabilities)
- Parallel execution for performance
- Reproducible results with random seed control

---

## Architecture Overview

### Core Components

1. **MonteCarloSimulator** - Main orchestrator for scenario generation
2. **CovariateModel** - VAR(1) model for forecasting covariates
3. **SimulationResult** - Dataclass containing paths and metrics
4. **RiskMetrics** - Helper class for regime-aware calculations

### High-Level Workflow

```
Load Fitted TVTP-HMM → Fit Covariate Model → Generate N Scenarios
                                                      ↓
                          ┌─────────────────────────┴─────────────────────┐
                          ↓                                               ↓
              Simulate Covariate Paths                     Simulate Returns & Regimes
              (VAR forward evolution)                      (TVTP transitions + emissions)
                          ↓                                               ↓
                          └─────────────────────────┬─────────────────────┘
                                                    ↓
                          Compute Regime-Aware Risk Metrics
                          (VaR, CVaR, Transition Stats, Regime Probabilities)
```

### Design Principles

- **Parallel execution**: Generate scenarios independently (embarrassingly parallel)
- **Reproducibility**: Accept random seed for deterministic output
- **Memory efficiency**: Stream scenarios through metric computation, don't store all paths
- **Performance target**: 1000 scenarios in <5 seconds

---

## Covariate Forecasting Model

### CovariateModel Class

```python
class CovariateModel:
    """
    Vector autoregression model for covariate forecasting.

    Fits VAR(1) model: Z_t = μ + Φ * Z_{t-1} + ε_t
    where ε_t ~ N(0, Σ)

    This captures both individual covariate dynamics and cross-correlations
    (e.g., VIX tends to spike when market drops).
    """

    def __init__(self, order: int = 1):
        """
        Initialize VAR model.

        Args:
            order: Autoregressive order (default: 1)
        """
        self.order = order
        self.mu = None       # Intercept vector (n_features,)
        self.Phi = None      # Coefficient matrix (n_features, n_features)
        self.Sigma = None    # Residual covariance (n_features, n_features)
        self.is_fitted = False

    def fit(self, covariates: np.ndarray):
        """
        Fit VAR(1) model to historical covariates.

        Uses OLS estimation per equation:
        For each feature i: Z_{i,t} = μ_i + Φ_{i,:} @ Z_{t-1} + ε_{i,t}

        Args:
            covariates: (T, n_features) historical covariate matrix
        """

    def simulate(
        self,
        initial_values: np.ndarray,
        n_steps: int,
        random_state: int = None
    ) -> np.ndarray:
        """
        Simulate covariate path forward.

        Args:
            initial_values: (n_features,) starting values (last observed)
            n_steps: Number of steps to simulate (e.g., 63 for 3 months)
            random_state: Random seed for reproducibility

        Returns:
            (n_steps, n_features) simulated covariate path
        """

    def check_stationarity(self) -> bool:
        """
        Check if fitted VAR is stationary.

        Computes eigenvalues of Φ matrix. Process is stationary if
        all eigenvalues have modulus < 1.

        Returns:
            True if stationary, False if explosive
        """
```

### Implementation Details

**Model Type**: VAR(1) - Vector Autoregression of order 1
- Each covariate depends on all previous covariate values
- Captures cross-correlations (e.g., VIX vs sector momentum)
- Simple enough for fast estimation and simulation

**Estimation Method**: OLS per equation
- Analytical solution (no iterative optimization)
- Fast: O(n_features^3) for matrix inversion
- Standard approach in econometrics

**Initial Conditions**: Last observed covariate values from historical data

**Stationarity Handling**:
- Check eigenvalues of Φ after fitting
- If explosive (eigenvalue > 1), log warning
- Optional: Scale down Φ to force stationarity

**Alternative (Simpler)**: Independent AR(1) per covariate
- Pro: Simpler, faster
- Con: Loses cross-correlation structure
- Decision: Use VAR(1) for realism, fall back to AR(1) if needed

---

## Monte Carlo Simulator

### MonteCarloSimulator Class

```python
class MonteCarloSimulator:
    """
    Monte Carlo scenario generator for fitted TVTP-HMM.

    Generates forward-looking return paths with evolving regimes
    and time-varying transition probabilities driven by covariate forecasts.
    """

    def __init__(
        self,
        model: TVTPHMM,
        historical_data: Dict[str, np.ndarray]
    ):
        """
        Initialize simulator with fitted model.

        Args:
            model: Fitted TVTPHMM instance
            historical_data: Dictionary containing:
                - 'returns': (T,) historical returns
                - 'covariates': (T, n_features) historical covariates
                - 'dates': (T,) date array
        """
        self.model = model
        self.historical_data = historical_data
        self.covariate_model = CovariateModel(order=1)
        self._is_ready = False

    def fit_covariate_model(self):
        """
        Fit VAR(1) to historical covariates.

        Must be called before simulate_scenarios().
        """

    def simulate_scenarios(
        self,
        n_scenarios: int = 1000,
        horizon_days: int = 63,     # ~3 months trading days
        random_state: int = None,
        n_jobs: int = -1            # Parallel workers (-1 = all CPUs)
    ) -> SimulationResult:
        """
        Generate Monte Carlo scenarios.

        Args:
            n_scenarios: Number of paths to generate
            horizon_days: Forecast horizon in trading days
            random_state: Random seed for reproducibility
            n_jobs: Number of parallel workers

        Returns:
            SimulationResult with aggregated metrics
        """
```

### Simulation Algorithm

**Per-Scenario Steps:**

```python
def _simulate_single_scenario(
    initial_state: int,
    initial_covariates: np.ndarray,
    model_params: Dict,
    covariate_params: Dict,
    horizon: int,
    seed: int
) -> Dict[str, Any]:
    """
    Generate single scenario path.

    Algorithm:
    1. Initialize from current regime state (filtered probability)
    2. Simulate covariate path using VAR(1)
    3. Simulate regime evolution using TVTP transitions
    4. Generate returns from state-specific emissions
    5. Compute path statistics (cumulative return, drawdown, transitions)

    Returns:
        Dictionary with summary statistics (not full path)
    """

    # 1. Get initial state
    np.random.seed(seed)
    current_state = initial_state

    # 2. Simulate covariates
    Z_path = np.zeros((horizon, n_features))
    Z_t = initial_covariates.copy()

    for t in range(horizon):
        # VAR(1): Z_t = μ + Φ @ Z_{t-1} + ε
        epsilon = np.random.multivariate_normal(
            np.zeros(n_features),
            covariate_params['Sigma']
        )
        Z_t = covariate_params['mu'] + covariate_params['Phi'] @ Z_t + epsilon
        Z_path[t] = Z_t

    # 3. Simulate regime evolution
    regime_path = np.zeros(horizon, dtype=int)
    state = current_state

    for t in range(horizon):
        # Get time-varying transition matrix
        A_t = compute_transition_matrix(
            state,
            Z_path[t],
            model_params['transition_weights']
        )

        # Sample next state
        state = np.random.choice(n_states, p=A_t[state])
        regime_path[t] = state

    # 4. Generate returns
    return_path = np.zeros(horizon)

    for t in range(horizon):
        state = regime_path[t]
        return_t = sample_emission(state, model_params['emission_params'])
        return_path[t] = return_t

    # 5. Compute summary statistics
    cumulative_return = np.exp(return_path.sum()) - 1

    # Maximum drawdown
    cum_wealth = np.exp(np.cumsum(return_path))
    running_max = np.maximum.accumulate(cum_wealth)
    drawdown = (cum_wealth - running_max) / running_max
    max_drawdown = drawdown.min()

    # Regime statistics
    n_transitions = (np.diff(regime_path) != 0).sum()
    final_regime = regime_path[-1]
    time_in_regime = np.bincount(regime_path, minlength=n_states) / horizon

    return {
        'cumulative_return': cumulative_return,
        'max_drawdown': max_drawdown,
        'n_transitions': n_transitions,
        'final_regime': final_regime,
        'time_in_regime': time_in_regime
    }
```

**Parallel Execution:**

```python
from joblib import Parallel, delayed

# Generate scenarios in parallel
scenario_results = Parallel(n_jobs=n_jobs)(
    delayed(_simulate_single_scenario)(
        initial_state=initial_state,
        initial_covariates=initial_covariates,
        model_params=model_params,
        covariate_params=covariate_params,
        horizon=horizon_days,
        seed=base_seed + i
    )
    for i in range(n_scenarios)
)

# Aggregate into SimulationResult
result = SimulationResult.from_scenario_list(scenario_results)
```

---

## Results Structure & Risk Metrics

### SimulationResult Dataclass

```python
@dataclass
class SimulationResult:
    """
    Container for Monte Carlo simulation results.

    Stores aggregated statistics rather than full paths for memory efficiency.
    """

    # Simulation parameters
    n_scenarios: int
    horizon_days: int
    simulation_date: str
    model_version: str
    random_seed: int

    # Aggregated path statistics (1 value per scenario)
    cumulative_returns: np.ndarray      # (n_scenarios,) final returns
    max_drawdowns: np.ndarray           # (n_scenarios,) worst drawdown
    n_transitions: np.ndarray           # (n_scenarios,) regime transitions
    final_regimes: np.ndarray           # (n_scenarios,) ending regime
    time_in_regime: np.ndarray          # (n_scenarios, n_states) % time

    # Computed risk metrics
    metrics: Dict[str, float]

    def to_dataframe(self) -> pd.DataFrame:
        """Convert to DataFrame for analysis."""

    def save(self, path: str):
        """Save result to disk (pickle)."""

    @classmethod
    def load(cls, path: str) -> 'SimulationResult':
        """Load from disk."""

    @classmethod
    def from_scenario_list(cls, scenarios: List[Dict]) -> 'SimulationResult':
        """Construct from list of scenario dictionaries."""
```

### RiskMetrics Class

```python
class RiskMetrics:
    """
    Compute regime-aware risk metrics from simulation results.
    """

    @staticmethod
    def compute_all(result: SimulationResult) -> Dict[str, float]:
        """
        Compute comprehensive risk metrics.

        Returns:
            Dictionary with all metrics (standard + regime-aware)
        """
        metrics = {}

        # Standard risk metrics
        metrics.update(RiskMetrics.compute_standard_metrics(result))

        # Regime-aware metrics
        metrics.update(RiskMetrics.compute_regime_metrics(result))

        return metrics

    @staticmethod
    def compute_standard_metrics(result: SimulationResult) -> Dict[str, float]:
        """
        Standard financial risk metrics.

        Returns:
            - var_95: 5th percentile of returns (Value at Risk)
            - var_99: 1st percentile of returns
            - cvar_95: Expected Shortfall (mean of worst 5%)
            - cvar_99: Expected Shortfall (mean of worst 1%)
            - mean_return: Expected return
            - std_return: Return volatility
            - max_drawdown_mean: Average max drawdown
            - max_drawdown_95: 95th percentile of max drawdown
            - prob_loss_10: P(loss > 10%)
            - prob_loss_20: P(loss > 20%)
            - prob_loss_30: P(loss > 30%)
        """

    @staticmethod
    def compute_regime_metrics(result: SimulationResult) -> Dict[str, float]:
        """
        Regime-specific metrics leveraging TVTP-HMM.

        Returns:
            - prob_regime_transition: % scenarios with ≥1 transition
            - expected_transitions: Mean number of transitions
            - prob_end_bull: P(ending in Bull regime)
            - prob_end_neutral: P(ending in Neutral regime)
            - prob_end_bear: P(ending in Bear regime)
            - expected_time_bull: Mean % time in Bull
            - expected_time_neutral: Mean % time in Neutral
            - expected_time_bear: Mean % time in Bear
            - return_given_bull: E[return | end in Bull]
            - return_given_neutral: E[return | end in Neutral]
            - return_given_bear: E[return | end in Bear]
            - empirical_transition_matrix: (n_states, n_states) transition frequencies
        """
```

### Metric Computation Details

**Value at Risk (VaR)**:
```python
var_95 = np.percentile(cumulative_returns, 5)  # 5th percentile
var_99 = np.percentile(cumulative_returns, 1)  # 1st percentile
```

**Conditional VaR (Expected Shortfall)**:
```python
threshold_95 = np.percentile(cumulative_returns, 5)
worst_5pct = cumulative_returns[cumulative_returns <= threshold_95]
cvar_95 = worst_5pct.mean()
```

**Probability of Regime Transition**:
```python
prob_transition = (n_transitions > 0).mean()
```

**Conditional Returns by Ending Regime**:
```python
bull_scenarios = final_regimes == 0
return_given_bull = cumulative_returns[bull_scenarios].mean()
```

---

## Performance Optimization

### Target: 1000 Scenarios in <5 Seconds

**Strategy 1: Numba JIT Compilation**

```python
import numba

@numba.jit(nopython=True)
def _simulate_single_scenario_numba(
    initial_state: int,
    initial_covariates: np.ndarray,
    transition_weights: np.ndarray,
    emission_mu: np.ndarray,
    emission_sigma: np.ndarray,
    var_mu: np.ndarray,
    var_phi: np.ndarray,
    var_sigma: np.ndarray,
    horizon: int,
    seed: int
) -> Tuple[float, float, int, int, np.ndarray]:
    """
    Numba-accelerated single scenario simulation.

    All parameters passed as numpy arrays (no Python objects).

    Returns:
        (cumulative_return, max_drawdown, n_transitions,
         final_regime, time_in_regime)
    """
    np.random.seed(seed)

    # Core simulation loop (optimized by Numba)
    # ...

    return results
```

**Strategy 2: Parallel Execution**

```python
from joblib import Parallel, delayed

# Use all CPU cores
results = Parallel(n_jobs=-1, backend='loky')(
    delayed(_simulate_single_scenario_numba)(...)
    for i in range(n_scenarios)
)
```

**Strategy 3: Memory Efficiency**

- Don't store full (horizon x n_scenarios) return paths
- Compute summary statistics per scenario
- Stream results through aggregation
- Expected memory: ~10 MB for 1000 scenarios (vs ~500 MB for full paths)

**Expected Performance Breakdown:**
```
Covariate model fitting:     ~100 ms  (one-time, before simulation)
1000 scenarios (parallel):   ~3-4 seconds
Metric computation:          ~50 ms
Total:                       ~4.2 seconds ✓ (meets <5s target)
```

---

## Public API & Usage

### Simple Usage Example

```python
from analysis.monte_carlo import MonteCarloSimulator
import joblib

# Load fitted model
model = joblib.load('saved_models/production/tvtp_hmm_20260104.pkl')

# Prepare historical data
historical_data = {
    'returns': returns,
    'covariates': covariates,
    'dates': dates
}

# Initialize simulator
simulator = MonteCarloSimulator(model, historical_data)

# Fit covariate model (VAR)
simulator.fit_covariate_model()

# Run simulation
result = simulator.simulate_scenarios(
    n_scenarios=1000,
    horizon_days=63,    # 3 months
    random_state=42
)

# Access metrics
print(f"VaR 95%: {result.metrics['var_95']:.2%}")
print(f"Expected Shortfall: {result.metrics['cvar_95']:.2%}")
print(f"P(regime transition): {result.metrics['prob_regime_transition']:.2%}")
print(f"Expected time in Bull: {result.metrics['expected_time_bull']:.1%}")

# Export results
result.save('results/simulation_20260104.pkl')
result.to_dataframe().to_csv('results/simulation_20260104.csv')
```

### CLI Interface

**Script**: `scripts/run_monte_carlo.py`

```python
"""
Monte Carlo simulation script for TVTP-HMM scenarios.

Usage:
    python scripts/run_monte_carlo.py [OPTIONS]

Examples:
    # Standard 3-month simulation
    python scripts/run_monte_carlo.py \
        --model saved_models/production/tvtp_hmm_20260104.pkl \
        --scenarios 1000 \
        --horizon 63

    # Long-horizon with more scenarios
    python scripts/run_monte_carlo.py \
        --model saved_models/production/tvtp_hmm_20260104.pkl \
        --scenarios 5000 \
        --horizon 126 \
        --output results/mc_6month.json
"""

import argparse

def main():
    parser = argparse.ArgumentParser(
        description='Monte Carlo simulation for TVTP-HMM'
    )
    parser.add_argument(
        '--model',
        required=True,
        help='Path to fitted TVTP-HMM model (.pkl)'
    )
    parser.add_argument(
        '--scenarios',
        type=int,
        default=1000,
        help='Number of scenarios to generate (default: 1000)'
    )
    parser.add_argument(
        '--horizon',
        type=int,
        default=63,
        help='Forecast horizon in trading days (default: 63)'
    )
    parser.add_argument(
        '--output',
        help='Output path for results (default: stdout)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        help='Random seed for reproducibility'
    )

    args = parser.parse_args()

    # Run simulation
    # Print/save results
```

**Example Output:**

```
[INFO] Loading model: saved_models/production/tvtp_hmm_20260104.pkl
[INFO] Fitting VAR(1) covariate model
[INFO] Generating 1000 scenarios (horizon=63 days, ~3 months)
[INFO] Simulation completed in 3.87s

STANDARD RISK METRICS:
  VaR 95%:              -12.3%
  VaR 99%:              -18.7%
  CVaR 95%:             -15.4%
  CVaR 99%:             -21.2%
  Mean Return:           2.1%
  Return Volatility:     8.9%
  Max Drawdown (mean):  -14.2%
  P(Loss > 10%):        22.3%
  P(Loss > 20%):         4.1%

REGIME-AWARE METRICS:
  P(Regime Transition):  67.8%
  Expected Transitions:   1.2
  P(End in Bull):        45.2%
  P(End in Neutral):     32.1%
  P(End in Bear):        22.7%

  Expected Time in Regime:
    Bull:    48.3%
    Neutral: 31.2%
    Bear:    20.5%

  Conditional Returns:
    Return | End Bull:     5.8%
    Return | End Neutral:  1.2%
    Return | End Bear:    -7.9%

[SUCCESS] Results saved to: results/monte_carlo_20260104.pkl
```

---

## Testing Strategy

### Unit Tests

**File**: `tests/test_monte_carlo.py`

#### CovariateModel Tests

```python
def test_var_fit_recovers_parameters():
    """
    Fit VAR to synthetic data with known parameters.
    Verify recovered μ, Φ, Σ are close to true values.
    """

def test_simulate_preserves_mean():
    """
    Simulate long path (10,000 steps), verify empirical mean
    converges to theoretical stationary mean.
    """

def test_simulate_reproducible():
    """
    Same random seed produces identical covariate paths.
    """

def test_stationarity_check():
    """
    Verify stationarity check correctly identifies explosive processes.
    """

def test_multivariate_correlation():
    """
    Verify VAR preserves cross-correlation structure.
    """
```

#### MonteCarloSimulator Tests

```python
def test_single_scenario_valid():
    """
    Single scenario returns, regimes in valid ranges.
    """

def test_regime_transitions_use_covariates():
    """
    Verify transition probabilities change with covariates.

    Run two simulations:
    1. High VIX initial condition
    2. Low VIX initial condition

    Verify transition rates differ as expected.
    """

def test_emission_distribution_correct():
    """
    Verify samples come from correct emission distributions.
    Generate many scenarios, check empirical mean/variance
    per regime match model parameters.
    """

def test_initial_conditions():
    """
    Verify simulation starts from current filtered state.
    """

def test_parallel_execution_speedup():
    """
    Verify parallel execution faster than serial.
    Check n_jobs=-1 uses all CPU cores.
    """

def test_reproducibility_with_seed():
    """
    Same random seed produces identical results.
    """
```

#### RiskMetrics Tests

```python
def test_var_calculation():
    """VaR matches np.percentile exactly."""

def test_cvar_always_worse_than_var():
    """CVaR ≤ VaR (mathematical property)."""

def test_regime_probabilities_sum_to_one():
    """P(Bull) + P(Neutral) + P(Bear) = 1.0"""

def test_conditional_returns_by_regime():
    """
    On average: E[return | Bull] > E[return | Neutral] > E[return | Bear]
    (stochastic, may occasionally fail - use large n_scenarios)
    """

def test_prob_loss_thresholds_ordered():
    """P(loss > 30%) ≤ P(loss > 20%) ≤ P(loss > 10%)"""
```

### Integration Tests

```python
def test_full_pipeline_end_to_end():
    """
    Complete workflow:
    1. Load fitted model
    2. Fit covariate model
    3. Generate scenarios
    4. Compute metrics
    5. Save/load results

    Verify all components integrate correctly.
    """

def test_known_distribution_convergence():
    """
    Use constant-transition HMM (no TVTP).
    Simulate many scenarios, verify empirical regime
    frequencies converge to theoretical stationary distribution.
    """

def test_covariate_impact_on_transitions():
    """
    Run simulations with different initial VIX levels.
    Verify transition probabilities change as expected
    based on TVTP model weights.
    """
```

### Performance Benchmarks

```python
def test_performance_target_1000_scenarios():
    """Verify 1000 scenarios complete in <5 seconds."""
    simulator = MonteCarloSimulator(model, data)
    simulator.fit_covariate_model()

    start = time.time()
    result = simulator.simulate_scenarios(
        n_scenarios=1000,
        horizon_days=63
    )
    elapsed = time.time() - start

    assert elapsed < 5.0, f"Too slow: {elapsed:.2f}s"

def test_memory_usage():
    """Verify memory stays below 100 MB for 1000 scenarios."""
    import tracemalloc

    tracemalloc.start()
    result = simulator.simulate_scenarios(n_scenarios=1000)
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 100 * 1024 * 1024, f"Memory: {peak / 1e6:.1f} MB"
```

### Validation Strategy

**Pre-Production Checklist:**
- [ ] Verify scenarios are diverse (not all identical)
- [ ] Check regime transitions respond to covariate changes
- [ ] Validate VaR/CVaR ordering (99% ≤ 95% ≤ mean)
- [ ] Test with all 3 regimes as initial state
- [ ] Benchmark parallel speedup (expect ~4-8x with 8 cores)
- [ ] Verify reproducibility with fixed seed
- [ ] Test memory usage with 10,000 scenarios
- [ ] Validate covariate paths don't explode (stationarity)
- [ ] Check empirical transition matrix is row-stochastic
- [ ] Compare regime statistics to theoretical stationary distribution

---

## File Structure

```
HMM_NVO/
├── analysis/
│   ├── __init__.py
│   ├── feature_selection.py      # Existing (Phase 4.1)
│   └── monte_carlo.py             # NEW: Monte Carlo simulator
├── scripts/
│   ├── run_feature_selection.py  # Existing
│   └── run_monte_carlo.py         # NEW: CLI for simulations
├── tests/
│   └── test_monte_carlo.py        # NEW: Unit + integration tests
├── results/
│   └── simulations/
│       ├── simulation_20260104.pkl
│       ├── simulation_20260104.csv
│       └── ...
└── docs/
    └── plans/
        └── 2026-01-04-monte-carlo-design.md  # This document
```

---

## Dependencies

**Existing Modules:**
- `models.tvtp_hmm.TVTPHMM` - Fitted model for simulation
- `models.emissions` - Emission sampling
- `models.transitions` - TVTP transition matrices

**New Dependencies:**
- `joblib` - Already in requirements.txt (parallel execution)
- `numba` - Already in requirements.txt (JIT compilation)

**No New Packages Required** ✓

---

## Future Enhancements (Out of Scope)

1. **Importance Sampling** - Bias towards tail scenarios for better VaR estimation
2. **Antithetic Variates** - Variance reduction technique
3. **Multi-Asset Simulation** - Extend to portfolio of correlated assets
4. **Custom Scenario Injection** - User provides specific covariate path
5. **Conditional Forecasting** - Constrain certain covariates (e.g., "VIX stays > 20")
6. **Visualization Dashboard** - Interactive plots of scenario distributions

---

## References

- [progress.md](../../progress.md) - Phase 4.3 requirements
- [HMM_Plan.md](../../HMM_Plan.md) - Section 8.2 Prediction Pipeline (scenario analysis)
- [2026-01-04-production-pipeline-design.md](2026-01-04-production-pipeline-design.md) - Model loading
- Lütkepohl, H. (2005). *New Introduction to Multiple Time Series Analysis*. Springer. (VAR models)

---

**Design Status**: Complete
**Next Steps**: Implementation → Unit Tests → Performance Benchmarking → Production Use
