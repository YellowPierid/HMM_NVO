"""
Unit tests for Monte Carlo simulation (Phase 4.3).

Tests:
- CovariateModel: VAR fitting, simulation, stationarity
- MonteCarloSimulator: scenario generation, parallel execution
- RiskMetrics: VaR/CVaR, regime metrics

Author: TVTP-HMM Project
Date: 2026-01-04
"""

import pytest
import numpy as np
import pandas as pd
import time
from unittest.mock import Mock, patch

from analysis.monte_carlo import (
    CovariateModel,
    MonteCarloSimulator,
    SimulationResult,
    RiskMetrics
)
from models.tvtp_hmm import TVTPHMM


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def synthetic_covariates():
    """Generate synthetic covariate data for testing."""
    np.random.seed(42)
    T = 200
    n_features = 3

    # AR(1) process for each feature
    covariates = np.zeros((T, n_features))
    for i in range(n_features):
        phi = 0.7
        for t in range(1, T):
            covariates[t, i] = phi * covariates[t-1, i] + np.random.randn() * 0.1

    return covariates


@pytest.fixture
def fitted_var_model(synthetic_covariates):
    """Fitted VAR model."""
    model = CovariateModel(order=1)
    model.fit(synthetic_covariates)
    return model


@pytest.fixture
def mock_tvtp_model():
    """Create mock TVTP-HMM model."""
    model = Mock()
    model.n_states = 3

    # Mock emission attributes (emissions.mu, emissions.sigma)
    model.emissions = Mock()
    model.emissions.mu = np.array([0.001, 0.0, -0.001])
    model.emissions.sigma = np.array([0.01, 0.015, 0.02])

    # Mock transition attributes (transitions.W)
    model.transitions = Mock()
    model.transitions.W = np.random.randn(3, 3, 4)  # (n_states, n_states, n_features+1) - includes intercept

    # Mock predict_proba
    model.predict_proba.return_value = np.array([[0.7, 0.2, 0.1]])

    model.model_version_ = 'test_v1'

    return model


# ============================================================================
# CovariateModel Tests
# ============================================================================

class TestCovariateModel:
    """Tests for CovariateModel class."""

    def test_var_fit_shape(self, synthetic_covariates):
        """Test VAR fitting produces correct parameter shapes."""
        model = CovariateModel(order=1)
        model.fit(synthetic_covariates)

        n_features = synthetic_covariates.shape[1]

        assert model.mu.shape == (n_features,)
        assert model.Phi.shape == (n_features, n_features)
        assert model.Sigma.shape == (n_features, n_features)
        assert model.is_fitted is True

    def test_simulate_reproducible(self, fitted_var_model):
        """Same random seed produces identical covariate paths."""
        initial = np.zeros(3)
        n_steps = 50

        path1 = fitted_var_model.simulate(initial, n_steps, random_state=42)
        path2 = fitted_var_model.simulate(initial, n_steps, random_state=42)

        np.testing.assert_array_equal(path1, path2)

    def test_simulate_preserves_mean(self, fitted_var_model):
        """Long simulation converges to stationary mean."""
        initial = np.zeros(3)
        n_steps = 5000

        path = fitted_var_model.simulate(initial, n_steps, random_state=42)

        # Theoretical stationary mean: μ_stat = (I - Φ)^{-1} μ
        I = np.eye(3)
        mu_stat = np.linalg.solve(I - fitted_var_model.Phi, fitted_var_model.mu)

        # Empirical mean (discard first 1000 for burn-in)
        empirical_mean = path[1000:].mean(axis=0)

        # Should be close (within 2 standard errors)
        np.testing.assert_allclose(empirical_mean, mu_stat, atol=0.1)

    def test_stationarity_check(self):
        """Verify stationarity check identifies explosive processes."""
        # Stationary process (eigenvalue < 1)
        model_stat = CovariateModel()
        model_stat.is_fitted = True
        model_stat.Phi = np.array([[0.5, 0.1], [0.1, 0.5]])
        assert model_stat.check_stationarity()

        # Explosive process (eigenvalue > 1)
        model_exp = CovariateModel()
        model_exp.is_fitted = True
        model_exp.Phi = np.array([[1.1, 0.0], [0.0, 0.5]])
        assert not model_exp.check_stationarity()


# ============================================================================
# MonteCarloSimulator Tests
# ============================================================================

class TestMonteCarloSimulator:
    """Tests for MonteCarloSimulator class."""

    def test_single_scenario_valid(self, mock_tvtp_model, synthetic_covariates):
        """Single scenario returns valid statistics."""
        historical_data = {
            'returns': np.random.randn(100) * 0.01,
            'covariates': synthetic_covariates[-100:],
            'dates': pd.date_range('2023-01-01', periods=100)
        }

        simulator = MonteCarloSimulator(mock_tvtp_model, historical_data)
        simulator.fit_covariate_model()

        result = simulator.simulate_scenarios(
            n_scenarios=10,
            horizon_days=20,
            random_state=42,
            n_jobs=1
        )

        assert len(result.cumulative_returns) == 10
        assert len(result.final_regimes) == 10
        assert np.all(result.final_regimes >= 0) and np.all(result.final_regimes < 3)

    def test_reproducibility_with_seed(self, mock_tvtp_model, synthetic_covariates):
        """Same random seed produces identical results."""
        historical_data = {
            'returns': np.random.randn(100) * 0.01,
            'covariates': synthetic_covariates[-100:],
            'dates': pd.date_range('2023-01-01', periods=100)
        }

        simulator = MonteCarloSimulator(mock_tvtp_model, historical_data)
        simulator.fit_covariate_model()

        result1 = simulator.simulate_scenarios(n_scenarios=50, horizon_days=20, random_state=42, n_jobs=1)
        result2 = simulator.simulate_scenarios(n_scenarios=50, horizon_days=20, random_state=42, n_jobs=1)

        np.testing.assert_array_equal(result1.cumulative_returns, result2.cumulative_returns)
        np.testing.assert_array_equal(result1.final_regimes, result2.final_regimes)


# ============================================================================
# RiskMetrics Tests
# ============================================================================

class TestRiskMetrics:
    """Tests for RiskMetrics class."""

    def test_var_calculation(self):
        """VaR matches np.percentile exactly."""
        returns = np.random.randn(1000) * 0.1

        var_95 = RiskMetrics.compute_standard_metrics(returns, np.zeros(1000))['var_95']
        expected = np.percentile(returns, 5)

        np.testing.assert_almost_equal(var_95, expected)

    def test_cvar_always_worse_than_var(self):
        """CVaR ≤ VaR (mathematical property)."""
        returns = np.random.randn(1000) * 0.1
        metrics = RiskMetrics.compute_standard_metrics(returns, np.zeros(1000))

        assert metrics['cvar_95'] <= metrics['var_95']
        assert metrics['cvar_99'] <= metrics['var_99']

    def test_regime_probabilities_sum_to_one(self):
        """P(Bull) + P(Neutral) + P(Bear) = 1.0"""
        final_regimes = np.random.randint(0, 3, size=1000)
        n_transitions = np.random.randint(0, 5, size=1000)
        time_in_regime = np.random.dirichlet([1, 1, 1], size=1000)
        returns = np.random.randn(1000) * 0.1

        metrics = RiskMetrics.compute_regime_metrics(
            returns, n_transitions, final_regimes, time_in_regime, 3
        )

        prob_sum = sum(metrics[f'prob_end_regime_{i}'] for i in range(3))
        np.testing.assert_almost_equal(prob_sum, 1.0)

    def test_prob_loss_thresholds_ordered(self):
        """P(loss > 30%) ≤ P(loss > 20%) ≤ P(loss > 10%)"""
        returns = np.random.randn(1000) * 0.1
        metrics = RiskMetrics.compute_standard_metrics(returns, np.zeros(1000))

        assert metrics['prob_loss_30'] <= metrics['prob_loss_20']
        assert metrics['prob_loss_20'] <= metrics['prob_loss_10']


# ============================================================================
# Integration Tests
# ============================================================================

@pytest.mark.integration
class TestMonteCarloIntegration:
    """Integration tests for full Monte Carlo pipeline."""

    def test_full_pipeline_end_to_end(self, synthetic_covariates):
        """Complete workflow with fitted TVTP model."""
        # Create simple fitted model
        from tests.synthetic_tvtp import generate_simple_tvtp_data

        returns, covariates, dates, _ = generate_simple_tvtp_data(T=150, n_features=3)

        model = TVTPHMM(n_states=3, n_features=covariates.shape[1])
        model.fit(returns, covariates, max_iter=10)

        historical_data = {
            'returns': returns,
            'covariates': covariates,
            'dates': dates
        }

        simulator = MonteCarloSimulator(model, historical_data)
        simulator.fit_covariate_model()

        result = simulator.simulate_scenarios(
            n_scenarios=100,
            horizon_days=20,
            random_state=42,
            n_jobs=1
        )

        # Verify result structure
        assert result.n_scenarios == 100
        assert result.horizon_days == 20
        assert len(result.cumulative_returns) == 100
        assert 'var_95' in result.metrics
        assert 'prob_regime_transition' in result.metrics
