"""
Student-t Emission Distribution for TVTP-HMM

Implements Student-t emission distribution with state-specific degrees of freedom
to capture heavy tails in stock returns (FDA events, competitor earnings).

Author: TVTP-HMM Implementation
Date: January 2026
"""

import numpy as np
from scipy.stats import t as student_t
from scipy.special import gammaln, digamma
from typing import Tuple
import logging

logger = logging.getLogger(__name__)


class StudentTEmission:
    """
    Student-t emission distribution for HMM states.

    r_t | S_t = s ~ t(nu_s, mu_s, sigma_s)

    State-specific degrees of freedom:
    - Bull (state 0): nu = 10 (moderate tails)
    - Neutral (state 1): nu = 6 (heavier tails)
    - Bear (state 2): nu = 4 (very heavy tails)

    This captures the empirical fact that bear markets have more extreme moves.
    """

    def __init__(self, n_states: int = 3):
        """
        Initialize Student-t emission parameters.

        Args:
            n_states: Number of hidden states (default: 3)
        """
        self.n_states = n_states

        # Initialize with reasonable stock return parameters
        # Bull: positive mean, low vol
        # Neutral: near-zero mean, moderate vol
        # Bear: negative mean, high vol
        self.mu = np.array([0.001, 0.0, -0.001])[:n_states]
        self.sigma = np.array([0.01, 0.015, 0.025])[:n_states]

        # State-specific degrees of freedom
        # Bull markets are less extreme, bear markets have fat tails
        self.nu = np.array([10.0, 6.0, 4.0])[:n_states]

        # Bounds for numerical stability
        self.nu_min = 2.5  # Must be > 2 for finite variance
        self.nu_max = 30.0  # Above 30, t-dist approximates Gaussian

    def log_prob(self, x: float, state: int) -> float:
        """
        Log probability of observation given state.

        Uses scipy for numerical stability.

        Args:
            x: Observation (log return)
            state: Hidden state index

        Returns:
            Log probability
        """
        return student_t.logpdf(
            x,
            df=self.nu[state],
            loc=self.mu[state],
            scale=self.sigma[state]
        )

    def log_prob_all_states(self, x: float) -> np.ndarray:
        """
        Log probability for all states.

        Args:
            x: Observation

        Returns:
            Array of log probabilities (n_states,)
        """
        return np.array([self.log_prob(x, s) for s in range(self.n_states)])

    def prob(self, x: float, state: int) -> float:
        """
        Probability (not log) of observation given state.

        Args:
            x: Observation
            state: Hidden state index

        Returns:
            Probability
        """
        return student_t.pdf(
            x,
            df=self.nu[state],
            loc=self.mu[state],
            scale=self.sigma[state]
        )

    def sample(self, state: int, n_samples: int = 1) -> np.ndarray:
        """
        Sample from emission distribution.

        Args:
            state: Hidden state index
            n_samples: Number of samples to generate

        Returns:
            Array of samples
        """
        return student_t.rvs(
            df=self.nu[state],
            loc=self.mu[state],
            scale=self.sigma[state],
            size=n_samples
        )

    def update_from_posteriors(
        self,
        observations: np.ndarray,
        gamma: np.ndarray
    ):
        """
        M-step update for emission parameters.

        Uses method-of-moments for nu estimation (faster than MLE).

        Args:
            observations: (T,) array of returns
            gamma: (T, n_states) posterior state probabilities
        """
        for s in range(self.n_states):
            weights = gamma[:, s]
            total_weight = weights.sum()

            if total_weight < 1e-8:
                logger.warning(f"[WARN] State {s} has near-zero posterior mass, skipping update")
                continue

            # Update location (mu)
            self.mu[s] = (weights * observations).sum() / total_weight

            # Update scale (sigma)
            residuals = observations - self.mu[s]
            variance = (weights * residuals ** 2).sum() / total_weight
            self.sigma[s] = np.sqrt(variance)

            # Ensure minimum scale
            self.sigma[s] = max(self.sigma[s], 1e-6)

            # Update degrees of freedom via method of moments
            # Kurtosis = 3 + 6/(nu - 4) for nu > 4
            # For nu <= 4, kurtosis is undefined/infinite
            standardized = residuals / self.sigma[s]
            weighted_kurtosis = (weights * standardized ** 4).sum() / total_weight

            # Solve for nu: kurtosis = 3 + 6/(nu - 4)
            if weighted_kurtosis > 3.0:
                nu_estimate = 4.0 + 6.0 / (weighted_kurtosis - 3.0)

                # Clip to bounds
                self.nu[s] = np.clip(nu_estimate, self.nu_min, self.nu_max)
            else:
                # Kurtosis too low, keep current nu
                pass

    def get_params(self) -> np.ndarray:
        """
        Flatten parameters for optimization.

        Returns:
            Flattened parameter vector:
            [mu_0, ..., mu_{n-1}, log(sigma_0), ..., log(sigma_{n-1}), nu_0, ..., nu_{n-1}]
        """
        return np.concatenate([
            self.mu,
            np.log(self.sigma),  # Log-transform for unconstrained optimization
            self.nu
        ])

    def set_params(self, params: np.ndarray):
        """
        Set parameters from flattened array.

        Args:
            params: Flattened parameter vector
        """
        self.mu = params[:self.n_states]
        self.sigma = np.exp(params[self.n_states:2*self.n_states])
        self.nu = params[2*self.n_states:3*self.n_states]

        # Enforce bounds
        self.nu = np.clip(self.nu, self.nu_min, self.nu_max)

    @property
    def n_params(self) -> int:
        """Number of free parameters."""
        return 3 * self.n_states

    def summary(self) -> str:
        """
        Return human-readable summary of emission parameters.

        Returns:
            Formatted string with parameter values
        """
        lines = ["Student-t Emission Parameters:"]
        state_names = ["Bull", "Neutral", "Bear"][:self.n_states]

        for s in range(self.n_states):
            name = state_names[s] if s < len(state_names) else f"State {s}"
            lines.append(
                f"  {name}: mu={self.mu[s]:.6f}, "
                f"sigma={self.sigma[s]:.6f}, "
                f"nu={self.nu[s]:.2f}"
            )

        return "\n".join(lines)


class GaussianEmission:
    """
    Gaussian emission distribution (simpler alternative to Student-t).

    r_t | S_t = s ~ N(mu_s, sigma_s^2)

    Provided for comparison and fallback.
    """

    def __init__(self, n_states: int = 3):
        """
        Initialize Gaussian emission parameters.

        Args:
            n_states: Number of hidden states
        """
        self.n_states = n_states

        # Initialize with reasonable stock return parameters
        self.mu = np.array([0.001, 0.0, -0.001])[:n_states]
        self.sigma = np.array([0.01, 0.015, 0.025])[:n_states]

    def log_prob(self, x: float, state: int) -> float:
        """Log probability of observation given state."""
        # Avoid scipy for simple Gaussian
        z = (x - self.mu[state]) / self.sigma[state]
        return -0.5 * (z ** 2 + np.log(2 * np.pi * self.sigma[state] ** 2))

    def log_prob_all_states(self, x: float) -> np.ndarray:
        """Log probability for all states."""
        return np.array([self.log_prob(x, s) for s in range(self.n_states)])

    def prob(self, x: float, state: int) -> float:
        """Probability (not log) of observation given state."""
        z = (x - self.mu[state]) / self.sigma[state]
        return np.exp(-0.5 * z ** 2) / (self.sigma[state] * np.sqrt(2 * np.pi))

    def sample(self, state: int, n_samples: int = 1) -> np.ndarray:
        """Sample from emission distribution."""
        return np.random.normal(self.mu[state], self.sigma[state], size=n_samples)

    def update_from_posteriors(
        self,
        observations: np.ndarray,
        gamma: np.ndarray
    ):
        """M-step update for emission parameters."""
        for s in range(self.n_states):
            weights = gamma[:, s]
            total_weight = weights.sum()

            if total_weight < 1e-8:
                continue

            # Weighted mean
            self.mu[s] = (weights * observations).sum() / total_weight

            # Weighted std
            sq_diff = (observations - self.mu[s]) ** 2
            self.sigma[s] = np.sqrt((weights * sq_diff).sum() / total_weight)

            # Ensure minimum variance
            self.sigma[s] = max(self.sigma[s], 1e-6)

    def get_params(self) -> np.ndarray:
        """Flatten parameters for optimization."""
        return np.concatenate([self.mu, np.log(self.sigma)])

    def set_params(self, params: np.ndarray):
        """Set parameters from flattened array."""
        self.mu = params[:self.n_states]
        self.sigma = np.exp(params[self.n_states:])

    @property
    def n_params(self) -> int:
        """Number of free parameters."""
        return 2 * self.n_states

    def summary(self) -> str:
        """Return human-readable summary of emission parameters."""
        lines = ["Gaussian Emission Parameters:"]
        state_names = ["Bull", "Neutral", "Bear"][:self.n_states]

        for s in range(self.n_states):
            name = state_names[s] if s < len(state_names) else f"State {s}"
            lines.append(
                f"  {name}: mu={self.mu[s]:.6f}, sigma={self.sigma[s]:.6f}"
            )

        return "\n".join(lines)
