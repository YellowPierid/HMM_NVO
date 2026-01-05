"""
Hamilton Filter for TVTP-HMM

Implements forward algorithm with time-varying transition probabilities.
Includes both pure NumPy and Numba-accelerated versions.

Reference:
    Hamilton, J. (1989). A New Approach to the Economic Analysis of
    Nonstationary Time Series. Econometrica, 57, 357-384.

Author: TVTP-HMM Implementation
Date: January 2026
"""

import numpy as np
import numba
from typing import Tuple
import logging

logger = logging.getLogger(__name__)


def hamilton_filter(
    observations: np.ndarray,
    covariates: np.ndarray,
    transitions,
    emissions,
    pi: np.ndarray
) -> Tuple[np.ndarray, float]:
    """
    Hamilton filter: Forward algorithm with time-varying transitions.

    Computes filtered state probabilities P(S_t | y_1:t, Z_1:t)

    Args:
        observations: (T,) array of observations (log returns)
        covariates: (T, n_features) covariate matrix
        transitions: TVTPTransition or ConstantTransition object
        emissions: StudentTEmission or GaussianEmission object
        pi: (n_states,) initial state distribution

    Returns:
        xi: (T, n_states) filtered state probabilities P(S_t | y_1:t)
        log_likelihood: Scalar log-likelihood log P(y_1:T | Z_1:T)
    """
    T = len(observations)
    n_states = len(pi)

    # Initialize filtered probabilities
    xi = np.zeros((T, n_states))
    log_likelihood = 0.0

    # Time t=0: P(S_0 | y_0) ∝ P(y_0 | S_0) * P(S_0)
    for s in range(n_states):
        emission_prob = emissions.prob(observations[0], s)
        xi[0, s] = pi[s] * emission_prob

    # Normalize and accumulate log-likelihood
    c0 = xi[0].sum()
    if c0 > 0:
        xi[0] /= c0
        log_likelihood += np.log(c0)
    else:
        logger.warning("[WARN] Zero probability at t=0, using uniform distribution")
        xi[0] = 1.0 / n_states
        log_likelihood += -1000  # Large penalty

    # Forward recursion for t=1, ..., T-1
    for t in range(1, T):
        # Get time-varying transition matrix
        A_t = transitions.get_transition_matrix(covariates[t])

        # Predict: P(S_t | y_1:t-1) = sum_i P(S_t | S_{t-1}=i) * P(S_{t-1}=i | y_1:t-1)
        predicted = xi[t-1] @ A_t

        # Update: P(S_t | y_1:t) ∝ P(y_t | S_t) * P(S_t | y_1:t-1)
        for s in range(n_states):
            emission_prob = emissions.prob(observations[t], s)
            xi[t, s] = emission_prob * predicted[s]

        # Normalize
        ct = xi[t].sum()
        if ct > 1e-300:
            xi[t] /= ct
            log_likelihood += np.log(ct)
        else:
            # Numerical underflow protection
            logger.warning(f"[WARN] Numerical underflow at t={t}, using uniform distribution")
            xi[t] = 1.0 / n_states
            log_likelihood += -100  # Penalty

    return xi, log_likelihood


@numba.jit(nopython=True)
def _norm_pdf_numba(x: float, mu: float, sigma: float) -> float:
    """
    Gaussian PDF (Numba-accelerated).

    Args:
        x: Observation
        mu: Mean
        sigma: Standard deviation

    Returns:
        Probability density
    """
    z = (x - mu) / sigma
    return np.exp(-0.5 * z ** 2) / (sigma * np.sqrt(2 * np.pi))


@numba.jit(nopython=True)
def _softmax_numba(x: np.ndarray) -> np.ndarray:
    """
    Softmax function (Numba-accelerated).

    Args:
        x: Logits

    Returns:
        Probabilities
    """
    exp_x = np.exp(x - np.max(x))
    return exp_x / exp_x.sum()


@numba.jit(nopython=True)
def hamilton_filter_numba(
    observations: np.ndarray,
    covariates: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    W: np.ndarray,
    pi: np.ndarray,
    n_states: int
) -> Tuple[np.ndarray, float]:
    """
    Numba-accelerated Hamilton filter for production speed.

    Note: Only supports Gaussian emissions (not Student-t) due to Numba limitations.
    For Student-t, use the standard hamilton_filter function.

    Args:
        observations: (T,) observations
        covariates: (T, n_features) covariates
        mu: (n_states,) emission means
        sigma: (n_states,) emission standard deviations
        W: (n_states, n_states, n_features+1) transition weights
        pi: (n_states,) initial distribution
        n_states: Number of states

    Returns:
        xi: (T, n_states) filtered probabilities
        log_likelihood: Log-likelihood
    """
    T = len(observations)
    xi = np.zeros((T, n_states))
    log_likelihood = 0.0

    # Time t=0
    for s in range(n_states):
        xi[0, s] = pi[s] * _norm_pdf_numba(observations[0], mu[s], sigma[s])

    c0 = xi[0].sum()
    if c0 > 0:
        xi[0] /= c0
        log_likelihood += np.log(c0)
    else:
        xi[0] = 1.0 / n_states
        log_likelihood += -1000

    # Forward recursion
    for t in range(1, T):
        # Build transition matrix at time t
        Z = np.concatenate((np.array([1.0]), covariates[t]))
        A_t = np.zeros((n_states, n_states))

        for i in range(n_states):
            logits = W[i] @ Z
            A_t[i] = _softmax_numba(logits)

        # Predict
        predicted = xi[t-1] @ A_t

        # Update
        for s in range(n_states):
            emission_prob = _norm_pdf_numba(observations[t], mu[s], sigma[s])
            xi[t, s] = emission_prob * predicted[s]

        # Normalize
        ct = xi[t].sum()
        if ct > 1e-300:
            xi[t] /= ct
            log_likelihood += np.log(ct)
        else:
            xi[t] = 1.0 / n_states
            log_likelihood += -100

    return xi, log_likelihood


def hamilton_filter_log_space(
    observations: np.ndarray,
    covariates: np.ndarray,
    transitions,
    emissions,
    pi: np.ndarray
) -> Tuple[np.ndarray, float]:
    """
    Hamilton filter in log-space for extreme numerical stability.

    Recommended when:
    - Long time series (T > 1000)
    - Very small transition probabilities
    - Student-t with heavy tails (nu < 5)

    Args:
        observations: (T,) observations
        covariates: (T, n_features) covariates
        transitions: Transition object
        emissions: Emission object
        pi: (n_states,) initial distribution

    Returns:
        xi: (T, n_states) filtered probabilities (in prob-space)
        log_likelihood: Log-likelihood
    """
    T = len(observations)
    n_states = len(pi)

    # Log-space filtered probabilities
    log_xi = np.zeros((T, n_states))
    log_likelihood = 0.0

    # Time t=0
    for s in range(n_states):
        log_emission = emissions.log_prob(observations[0], s)
        log_xi[0, s] = np.log(pi[s]) + log_emission

    # Normalize (log-sum-exp trick)
    max_log = log_xi[0].max()
    log_sum = max_log + np.log(np.exp(log_xi[0] - max_log).sum())
    log_xi[0] -= log_sum
    log_likelihood += log_sum

    # Forward recursion
    for t in range(1, T):
        # Get transition matrix
        A_t = transitions.get_transition_matrix(covariates[t])
        log_A_t = np.log(A_t + 1e-300)

        # Predict in log-space
        for j in range(n_states):
            # log P(S_t=j | y_1:t-1) = log sum_i exp(log P(S_{t-1}=i | y_1:t-1) + log A[i,j])
            log_terms = log_xi[t-1] + log_A_t[:, j]
            max_log = log_terms.max()
            log_predicted_j = max_log + np.log(np.exp(log_terms - max_log).sum())

            # Update
            log_emission = emissions.log_prob(observations[t], j)
            log_xi[t, j] = log_predicted_j + log_emission

        # Normalize
        max_log = log_xi[t].max()
        log_sum = max_log + np.log(np.exp(log_xi[t] - max_log).sum())
        log_xi[t] -= log_sum
        log_likelihood += log_sum

    # Convert back to prob-space for output
    xi = np.exp(log_xi)

    return xi, log_likelihood


def diagnose_filter_stability(
    xi: np.ndarray,
    log_likelihood: float,
    observations: np.ndarray
) -> dict:
    """
    Diagnose numerical stability of filter output.

    Args:
        xi: Filtered probabilities
        log_likelihood: Log-likelihood
        observations: Observations

    Returns:
        Dictionary with diagnostic metrics
    """
    T, n_states = xi.shape

    # Check for probability violations
    prob_violations = (xi < 0).sum() + (xi > 1).sum()
    sum_violations = np.abs(xi.sum(axis=1) - 1.0).max()

    # Check for underflow (uniform distributions)
    uniform_threshold = 0.01
    is_uniform = np.abs(xi - 1.0 / n_states).max(axis=1) < uniform_threshold
    n_uniform = is_uniform.sum()

    # Entropy of state distributions (low = confident, high = uncertain)
    entropy = -(xi * np.log(xi + 1e-10)).sum(axis=1)
    max_entropy = np.log(n_states)

    diagnostics = {
        'prob_violations': prob_violations,
        'max_sum_violation': sum_violations,
        'n_uniform_timesteps': n_uniform,
        'pct_uniform': 100 * n_uniform / T,
        'mean_entropy': entropy.mean(),
        'max_entropy': max_entropy,
        'entropy_ratio': entropy.mean() / max_entropy,
        'log_likelihood': log_likelihood,
        'll_per_obs': log_likelihood / T,
        'has_warnings': (prob_violations > 0) or (n_uniform > T * 0.1)
    }

    if diagnostics['has_warnings']:
        logger.warning(
            f"[WARN] Filter stability issues detected:\n"
            f"  Probability violations: {prob_violations}\n"
            f"  Max sum violation: {sum_violations:.6f}\n"
            f"  Uniform timesteps: {n_uniform} ({100*n_uniform/T:.1f}%)\n"
            f"  Consider using log-space filter or reducing time horizon"
        )

    return diagnostics
