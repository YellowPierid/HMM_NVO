"""
Monte Carlo simulation for TVTP-HMM scenario generation.

This module provides:
- CovariateModel: VAR(1) model for covariate forecasting
- MonteCarloSimulator: Forward-looking scenario generation
- SimulationResult: Results container with metrics
- RiskMetrics: Regime-aware risk calculations

Design:
- Generate 1000 scenarios in <5 seconds
- Parallel execution with joblib
- Memory efficient (stream results, don't store full paths)
- Reproducible with random seed control

Author: TVTP-HMM Project
Date: 2026-01-04
"""

import logging
import time
import pickle
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

logger = logging.getLogger(__name__)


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
        self.mu = None  # Intercept vector (n_features,)
        self.Phi = None  # Coefficient matrix (n_features, n_features)
        self.Sigma = None  # Residual covariance (n_features, n_features)
        self.is_fitted = False
        self.n_features = None

    def fit(self, covariates: np.ndarray):
        """
        Fit VAR(1) model to historical covariates.

        Uses OLS estimation per equation:
        For each feature i: Z_{i,t} = μ_i + Φ_{i,:} @ Z_{t-1} + ε_{i,t}

        Args:
            covariates: (T, n_features) historical covariate matrix
        """
        T, n_features = covariates.shape
        self.n_features = n_features

        if T < 2 * self.order:
            raise ValueError(f"Need at least {2*self.order} observations, got {T}")

        # Prepare lagged data for VAR(1)
        # Y = Z_t (from t=1 to T-1)
        # X = [1, Z_{t-1}] (from t=0 to T-2)
        Y = covariates[self.order:, :]  # (T-1, n_features)
        X_lag = covariates[:-self.order, :]  # (T-1, n_features)

        # Add intercept
        X = np.column_stack([np.ones(len(X_lag)), X_lag])  # (T-1, n_features+1)

        # OLS estimation per equation
        # β = (X'X)^{-1} X'Y
        try:
            beta = np.linalg.solve(X.T @ X, X.T @ Y)  # (n_features+1, n_features)
        except np.linalg.LinAlgError:
            logger.warning("[WARN] Singular matrix in VAR estimation, using pseudo-inverse")
            beta = np.linalg.pinv(X.T @ X) @ (X.T @ Y)

        # Extract intercept and coefficient matrix
        self.mu = beta[0, :]  # (n_features,)
        self.Phi = beta[1:, :].T  # (n_features, n_features) - transposed

        # Compute residual covariance
        Y_pred = X @ beta
        residuals = Y - Y_pred  # (T-1, n_features)
        self.Sigma = (residuals.T @ residuals) / (len(residuals) - self.order * n_features - 1)

        # Add small diagonal for numerical stability
        self.Sigma += np.eye(n_features) * 1e-8

        self.is_fitted = True

        logger.info(f"[INFO] Fitted VAR({self.order}) model: {n_features} features, {T} observations")

        # Check stationarity
        is_stationary = self.check_stationarity()
        if not is_stationary:
            logger.warning("[WARN] VAR model may be non-stationary (eigenvalue > 0.99)")

    def simulate(
        self,
        initial_values: np.ndarray,
        n_steps: int,
        random_state: Optional[int] = None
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
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before simulation")

        if len(initial_values) != self.n_features:
            raise ValueError(f"Expected {self.n_features} features, got {len(initial_values)}")

        if random_state is not None:
            rng = np.random.RandomState(random_state)
        else:
            rng = np.random

        # Simulate forward
        Z_path = np.zeros((n_steps, self.n_features))
        Z_t = initial_values.copy()

        for t in range(n_steps):
            # VAR(1): Z_t = μ + Φ @ Z_{t-1} + ε_t
            epsilon = rng.multivariate_normal(np.zeros(self.n_features), self.Sigma)
            Z_t = self.mu + self.Phi @ Z_t + epsilon
            Z_path[t] = Z_t

        return Z_path

    def check_stationarity(self) -> bool:
        """
        Check if fitted VAR is stationary.

        Computes eigenvalues of Φ matrix. Process is stationary if
        all eigenvalues have modulus < 1.

        Returns:
            True if stationary, False if explosive
        """
        if not self.is_fitted:
            return False

        eigenvalues = np.linalg.eigvals(self.Phi)
        max_eigenvalue = np.max(np.abs(eigenvalues))

        # Use 0.99 threshold (conservative)
        return max_eigenvalue < 0.99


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
    random_seed: Optional[int]

    # Aggregated path statistics (1 value per scenario)
    cumulative_returns: np.ndarray  # (n_scenarios,) final returns
    max_drawdowns: np.ndarray  # (n_scenarios,) worst drawdown
    n_transitions: np.ndarray  # (n_scenarios,) regime transitions
    final_regimes: np.ndarray  # (n_scenarios,) ending regime
    time_in_regime: np.ndarray  # (n_scenarios, n_states) % time

    # Computed risk metrics
    metrics: Dict[str, float]

    def to_dataframe(self) -> pd.DataFrame:
        """Convert scenario results to DataFrame for analysis."""
        data = {
            'cumulative_return': self.cumulative_returns,
            'max_drawdown': self.max_drawdowns,
            'n_transitions': self.n_transitions,
            'final_regime': self.final_regimes,
        }

        # Add time in each regime
        n_states = self.time_in_regime.shape[1]
        for i in range(n_states):
            data[f'time_in_regime_{i}'] = self.time_in_regime[:, i]

        return pd.DataFrame(data)

    def save(self, path: str):
        """Save result to disk (pickle)."""
        with open(path, 'wb') as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info(f"[SUCCESS] Saved simulation results: {path}")

    @classmethod
    def load(cls, path: str) -> 'SimulationResult':
        """Load from disk."""
        with open(path, 'rb') as f:
            result = pickle.load(f)
        logger.info(f"[INFO] Loaded simulation results: {path}")
        return result

    @classmethod
    def from_scenario_list(
        cls,
        scenarios: List[Dict],
        n_scenarios: int,
        horizon_days: int,
        simulation_date: str,
        model_version: str,
        random_seed: Optional[int],
        n_states: int
    ) -> 'SimulationResult':
        """Construct from list of scenario dictionaries."""
        # Extract arrays
        cumulative_returns = np.array([s['cumulative_return'] for s in scenarios])
        max_drawdowns = np.array([s['max_drawdown'] for s in scenarios])
        n_transitions = np.array([s['n_transitions'] for s in scenarios])
        final_regimes = np.array([s['final_regime'] for s in scenarios])
        time_in_regime = np.array([s['time_in_regime'] for s in scenarios])

        # Compute metrics
        metrics = RiskMetrics.compute_all(
            cumulative_returns,
            max_drawdowns,
            n_transitions,
            final_regimes,
            time_in_regime,
            n_states
        )

        return cls(
            n_scenarios=n_scenarios,
            horizon_days=horizon_days,
            simulation_date=simulation_date,
            model_version=model_version,
            random_seed=random_seed,
            cumulative_returns=cumulative_returns,
            max_drawdowns=max_drawdowns,
            n_transitions=n_transitions,
            final_regimes=final_regimes,
            time_in_regime=time_in_regime,
            metrics=metrics
        )


class RiskMetrics:
    """
    Compute regime-aware risk metrics from simulation results.
    """

    @staticmethod
    def compute_all(
        cumulative_returns: np.ndarray,
        max_drawdowns: np.ndarray,
        n_transitions: np.ndarray,
        final_regimes: np.ndarray,
        time_in_regime: np.ndarray,
        n_states: int
    ) -> Dict[str, float]:
        """
        Compute comprehensive risk metrics.

        Returns:
            Dictionary with all metrics (standard + regime-aware)
        """
        metrics = {}

        # Standard metrics
        metrics.update(RiskMetrics.compute_standard_metrics(
            cumulative_returns,
            max_drawdowns
        ))

        # Regime-aware metrics
        metrics.update(RiskMetrics.compute_regime_metrics(
            cumulative_returns,
            n_transitions,
            final_regimes,
            time_in_regime,
            n_states
        ))

        return metrics

    @staticmethod
    def compute_standard_metrics(
        cumulative_returns: np.ndarray,
        max_drawdowns: np.ndarray
    ) -> Dict[str, float]:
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
        metrics = {}

        # VaR
        metrics['var_95'] = float(np.percentile(cumulative_returns, 5))
        metrics['var_99'] = float(np.percentile(cumulative_returns, 1))

        # CVaR (Expected Shortfall)
        threshold_95 = np.percentile(cumulative_returns, 5)
        worst_5pct = cumulative_returns[cumulative_returns <= threshold_95]
        metrics['cvar_95'] = float(worst_5pct.mean()) if len(worst_5pct) > 0 else metrics['var_95']

        threshold_99 = np.percentile(cumulative_returns, 1)
        worst_1pct = cumulative_returns[cumulative_returns <= threshold_99]
        metrics['cvar_99'] = float(worst_1pct.mean()) if len(worst_1pct) > 0 else metrics['var_99']

        # Return statistics
        metrics['mean_return'] = float(cumulative_returns.mean())
        metrics['std_return'] = float(cumulative_returns.std())

        # Drawdown statistics
        metrics['max_drawdown_mean'] = float(max_drawdowns.mean())
        metrics['max_drawdown_95'] = float(np.percentile(max_drawdowns, 5))  # 5th percentile (worst)

        # Probability of losses
        metrics['prob_loss_10'] = float((cumulative_returns < -0.10).mean())
        metrics['prob_loss_20'] = float((cumulative_returns < -0.20).mean())
        metrics['prob_loss_30'] = float((cumulative_returns < -0.30).mean())

        return metrics

    @staticmethod
    def compute_regime_metrics(
        cumulative_returns: np.ndarray,
        n_transitions: np.ndarray,
        final_regimes: np.ndarray,
        time_in_regime: np.ndarray,
        n_states: int
    ) -> Dict[str, float]:
        """
        Regime-specific metrics leveraging TVTP-HMM.

        Returns:
            - prob_regime_transition: % scenarios with ≥1 transition
            - expected_transitions: Mean number of transitions
            - prob_end_regime_X: P(ending in regime X)
            - expected_time_regime_X: Mean % time in regime X
            - return_given_regime_X: E[return | end in regime X]
        """
        metrics = {}

        # Transition statistics
        metrics['prob_regime_transition'] = float((n_transitions > 0).mean())
        metrics['expected_transitions'] = float(n_transitions.mean())

        # Ending regime probabilities
        for regime in range(n_states):
            prob = (final_regimes == regime).mean()
            metrics[f'prob_end_regime_{regime}'] = float(prob)

        # Expected time in each regime
        for regime in range(n_states):
            expected_time = time_in_regime[:, regime].mean()
            metrics[f'expected_time_regime_{regime}'] = float(expected_time)

        # Conditional returns by ending regime
        for regime in range(n_states):
            regime_mask = final_regimes == regime
            if regime_mask.sum() > 0:
                cond_return = cumulative_returns[regime_mask].mean()
                metrics[f'return_given_regime_{regime}'] = float(cond_return)
            else:
                metrics[f'return_given_regime_{regime}'] = np.nan

        return metrics


class MonteCarloSimulator:
    """
    Monte Carlo scenario generator for fitted TVTP-HMM.

    Generates forward-looking return paths with evolving regimes
    and time-varying transition probabilities driven by covariate forecasts.
    """

    def __init__(
        self,
        model,  # TVTPHMM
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
        logger.info("[INFO] Fitting VAR(1) covariate model")
        self.covariate_model.fit(self.historical_data['covariates'])
        self._is_ready = True

    def simulate_scenarios(
        self,
        n_scenarios: int = 1000,
        horizon_days: int = 63,  # ~3 months trading days
        random_state: Optional[int] = None,
        n_jobs: int = -1  # Parallel workers (-1 = all CPUs)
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
        if not self._is_ready:
            raise RuntimeError("Must call fit_covariate_model() first")

        logger.info(f"[INFO] Generating {n_scenarios} scenarios (horizon={horizon_days} days)")

        start_time = time.time()

        # Get initial conditions
        initial_state = self._get_initial_state()
        initial_covariates = self.historical_data['covariates'][-1, :].copy()

        # Extract model parameters
        model_params = self._extract_model_parameters()
        covariate_params = self._extract_covariate_parameters()

        # Generate scenarios in parallel
        if random_state is not None:
            base_seed = random_state
        else:
            base_seed = np.random.randint(0, 2**31)

        scenarios = Parallel(n_jobs=n_jobs)(
            delayed(self._simulate_single_scenario)(
                initial_state=initial_state,
                initial_covariates=initial_covariates,
                model_params=model_params,
                covariate_params=covariate_params,
                horizon=horizon_days,
                seed=base_seed + i
            )
            for i in range(n_scenarios)
        )

        # Aggregate results
        model_version = getattr(self.model, 'model_version_', 'unknown')
        result = SimulationResult.from_scenario_list(
            scenarios=scenarios,
            n_scenarios=n_scenarios,
            horizon_days=horizon_days,
            simulation_date=datetime.now().strftime('%Y-%m-%d'),
            model_version=model_version,
            random_seed=random_state,
            n_states=self.model.n_states
        )

        elapsed = time.time() - start_time
        logger.info(f"[SUCCESS] Simulation completed in {elapsed:.2f}s")

        return result

    def _get_initial_state(self) -> int:
        """
        Determine initial state from current filtered probabilities.

        Uses most likely regime from last observation.
        """
        # Get filtered probabilities from most recent data
        returns = self.historical_data['returns']
        covariates = self.historical_data['covariates']

        # Predict probabilities for last observation
        probs = self.model.predict_proba(returns, covariates, use_smoother=False)
        initial_state = np.argmax(probs[-1, :])

        logger.info(f"[INFO] Initial state: {initial_state}, probabilities: {probs[-1, :]}")

        return initial_state

    def _extract_model_parameters(self) -> Dict[str, Any]:
        """Extract model parameters for simulation."""
        # Use direct attribute access instead of get_parameters()
        # StudentTEmission has: mu, sigma, nu
        # TVTPTransition has: W (weights matrix)
        
        return {
            'emission_mus': self.model.emissions.mu,
            'emission_sigmas': self.model.emissions.sigma,
            'transition_weights': self.model.transitions.W,
            'n_states': self.model.n_states
        }

    def _extract_covariate_parameters(self) -> Dict[str, Any]:
        """Extract covariate model parameters."""
        return {
            'mu': self.covariate_model.mu,
            'Phi': self.covariate_model.Phi,
            'Sigma': self.covariate_model.Sigma,
            'n_features': self.covariate_model.n_features
        }

    @staticmethod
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
        1. Initialize from current regime state
        2. Simulate covariate path using VAR(1)
        3. Simulate regime evolution using TVTP transitions
        4. Generate returns from state-specific emissions
        5. Compute path statistics

        Returns:
            Dictionary with summary statistics (not full path)
        """
        np.random.seed(seed)

        n_states = model_params['n_states']
        n_features = covariate_params['n_features']

        # 1. Simulate covariates (VAR forward evolution)
        Z_path = np.zeros((horizon, n_features))
        Z_t = initial_covariates.copy()

        for t in range(horizon):
            epsilon = np.random.multivariate_normal(
                np.zeros(n_features),
                covariate_params['Sigma']
            )
            Z_t = covariate_params['mu'] + covariate_params['Phi'] @ Z_t + epsilon
            Z_path[t] = Z_t

        # 2. Simulate regime evolution (TVTP transitions)
        regime_path = np.zeros(horizon, dtype=int)
        state = initial_state

        for t in range(horizon):
            # Compute time-varying transition matrix
            # Add intercept to covariates
            Z_t_with_intercept = np.concatenate([[1.0], Z_path[t]])

            # Softmax transition: P(j | i, Z_t) = softmax(W[i] @ Z_t)[j]
            logits = model_params['transition_weights'][state] @ Z_t_with_intercept
            exp_logits = np.exp(logits - np.max(logits))  # Numerical stability
            probs = exp_logits / exp_logits.sum()

            # Sample next state
            state = np.random.choice(n_states, p=probs)
            regime_path[t] = state

        # 3. Generate returns (state-specific Gaussian emissions)
        return_path = np.zeros(horizon)

        for t in range(horizon):
            state = regime_path[t]
            mu = model_params['emission_mus'][state]
            sigma = model_params['emission_sigmas'][state]
            return_t = np.random.normal(mu, sigma)
            return_path[t] = return_t

        # 4. Compute summary statistics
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
