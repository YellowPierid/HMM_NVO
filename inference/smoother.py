"""
Kim Smoother for TVTP-HMM

Implements backward algorithm with time-varying transition probabilities.
Computes smoothed state probabilities P(S_t | y_1:T, Z_1:T).

Reference:
    Kim, C. (1994). Dynamic Linear Models with Markov-Switching.
    Journal of Econometrics, 60, 1-22.

Author: TVTP-HMM Implementation
Date: January 2026
"""

import numpy as np
from typing import Tuple
import logging

logger = logging.getLogger(__name__)


def kim_smoother(
    observations: np.ndarray,
    covariates: np.ndarray,
    xi: np.ndarray,
    transitions,
    emissions
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Kim smoother: Backward pass for smoothed probabilities.

    Computes:
    - gamma[t, s] = P(S_t=s | y_1:T, Z_1:T) (smoothed state probabilities)
    - xi_joint[t, i, j] = P(S_t=i, S_{t+1}=j | y_1:T, Z_1:T) (joint probabilities)

    Args:
        observations: (T,) observations
        covariates: (T, n_features) covariates
        xi: (T, n_states) filtered probabilities from Hamilton filter
        transitions: Transition object
        emissions: Emission object

    Returns:
        gamma: (T, n_states) smoothed probabilities P(S_t | y_1:T)
        xi_joint: (T-1, n_states, n_states) joint smoothed P(S_t, S_{t+1} | y_1:T)
    """
    T, n_states = xi.shape

    # Initialize smoothed probabilities
    gamma = np.zeros((T, n_states))
    xi_joint = np.zeros((T-1, n_states, n_states))

    # Terminal condition: gamma[T-1] = xi[T-1] (filtered = smoothed at last time)
    gamma[-1] = xi[-1]

    # Backward recursion for t = T-2, ..., 0
    for t in range(T-2, -1, -1):
        # Get transition matrix for next time step
        A_t1 = transitions.get_transition_matrix(covariates[t+1])

        # Compute joint probabilities: P(S_t=i, S_{t+1}=j | y_1:T)
        for i in range(n_states):
            for j in range(n_states):
                # Bayes' rule:
                # P(S_t=i, S_{t+1}=j | y_1:T) = P(S_t=i | y_1:t) * P(S_{t+1}=j | S_t=i, Z_{t+1})
                #                                 * P(S_{t+1}=j | y_{t+2:T}) / P(S_{t+1}=j | y_1:t)

                # Predicted probability for next state
                predicted_j = (xi[t] @ A_t1[:, j])

                if predicted_j > 1e-10:
                    # Joint probability
                    xi_joint[t, i, j] = (
                        xi[t, i] * A_t1[i, j] * gamma[t+1, j] / predicted_j
                    )
                else:
                    # Avoid division by zero
                    xi_joint[t, i, j] = 0.0

        # Marginalize to get smoothed state probabilities
        gamma[t] = xi_joint[t].sum(axis=1)

        # Normalize to ensure valid probability distribution
        gamma_sum = gamma[t].sum()
        if gamma_sum > 1e-10:
            gamma[t] /= gamma_sum
        else:
            # Fallback to filtered probabilities
            logger.warning(f"[WARN] Smoother normalization issue at t={t}, using filtered probs")
            gamma[t] = xi[t]

    return gamma, xi_joint


def smoother_log_space(
    observations: np.ndarray,
    covariates: np.ndarray,
    log_xi: np.ndarray,
    transitions,
    emissions
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Kim smoother in log-space for numerical stability.

    Args:
        observations: (T,) observations
        covariates: (T, n_features) covariates
        log_xi: (T, n_states) log filtered probabilities
        transitions: Transition object
        emissions: Emission object

    Returns:
        gamma: (T, n_states) smoothed probabilities (in prob-space)
        xi_joint: (T-1, n_states, n_states) joint probabilities (in prob-space)
    """
    T, n_states = log_xi.shape

    # Log-space smoothed probabilities
    log_gamma = np.zeros((T, n_states))
    log_xi_joint = np.zeros((T-1, n_states, n_states))

    # Terminal condition
    log_gamma[-1] = log_xi[-1]

    # Backward recursion
    for t in range(T-2, -1, -1):
        # Get transition matrix
        A_t1 = transitions.get_transition_matrix(covariates[t+1])
        log_A_t1 = np.log(A_t1 + 1e-300)

        # Compute joint log probabilities
        for i in range(n_states):
            for j in range(n_states):
                # log P(S_{t+1}=j | y_1:t) = log sum_i exp(log xi[t,i] + log A[i,j])
                log_terms = log_xi[t] + log_A_t1[:, j]
                max_log = log_terms.max()
                log_predicted_j = max_log + np.log(np.exp(log_terms - max_log).sum())

                # log P(S_t=i, S_{t+1}=j | y_1:T)
                log_xi_joint[t, i, j] = (
                    log_xi[t, i] + log_A_t1[i, j] + log_gamma[t+1, j] - log_predicted_j
                )

        # Marginalize: log P(S_t=i | y_1:T) = log sum_j exp(log P(S_t=i, S_{t+1}=j | y_1:T))
        for i in range(n_states):
            log_terms = log_xi_joint[t, i]
            max_log = log_terms.max()
            log_gamma[t, i] = max_log + np.log(np.exp(log_terms - max_log).sum())

        # Normalize
        max_log = log_gamma[t].max()
        log_sum = max_log + np.log(np.exp(log_gamma[t] - max_log).sum())
        log_gamma[t] -= log_sum

    # Convert to prob-space
    gamma = np.exp(log_gamma)
    xi_joint = np.exp(log_xi_joint)

    return gamma, xi_joint


def forward_backward(
    observations: np.ndarray,
    covariates: np.ndarray,
    transitions,
    emissions,
    pi: np.ndarray,
    use_log_space: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Full forward-backward algorithm (Hamilton filter + Kim smoother).

    Convenience function that combines filtering and smoothing.

    Args:
        observations: (T,) observations
        covariates: (T, n_features) covariates
        transitions: Transition object
        emissions: Emission object
        pi: (n_states,) initial distribution
        use_log_space: Whether to use log-space for stability

    Returns:
        xi: (T, n_states) filtered probabilities
        gamma: (T, n_states) smoothed probabilities
        xi_joint: (T-1, n_states, n_states) joint probabilities
        log_likelihood: Log-likelihood
    """
    # Import here to avoid circular dependency
    from .hamilton_filter import hamilton_filter, hamilton_filter_log_space

    if use_log_space:
        # Log-space implementation
        xi, log_likelihood = hamilton_filter_log_space(
            observations, covariates, transitions, emissions, pi
        )
        log_xi = np.log(xi + 1e-300)
        gamma, xi_joint = smoother_log_space(
            observations, covariates, log_xi, transitions, emissions
        )
    else:
        # Standard implementation
        xi, log_likelihood = hamilton_filter(
            observations, covariates, transitions, emissions, pi
        )
        gamma, xi_joint = kim_smoother(
            observations, covariates, xi, transitions, emissions
        )

    return xi, gamma, xi_joint, log_likelihood


def compute_expected_transitions(
    xi_joint: np.ndarray,
    n_states: int
) -> np.ndarray:
    """
    Compute expected number of transitions from EM algorithm.

    Used in M-step to update transition matrix (for constant-transition HMM).

    Args:
        xi_joint: (T-1, n_states, n_states) joint probabilities
        n_states: Number of states

    Returns:
        Expected transitions matrix (n_states, n_states)
    """
    # Sum over time
    expected = xi_joint.sum(axis=0)

    # Ensure numerical stability
    expected = np.maximum(expected, 1e-10)

    return expected


def compute_expected_states(
    gamma: np.ndarray
) -> np.ndarray:
    """
    Compute expected number of visits to each state.

    Args:
        gamma: (T, n_states) smoothed probabilities

    Returns:
        Expected state counts (n_states,)
    """
    return gamma.sum(axis=0)


def diagnose_smoother_stability(
    gamma: np.ndarray,
    xi: np.ndarray,
    xi_joint: np.ndarray
) -> dict:
    """
    Diagnose numerical stability of smoother output.

    Args:
        gamma: Smoothed probabilities
        xi: Filtered probabilities
        xi_joint: Joint probabilities

    Returns:
        Dictionary with diagnostic metrics
    """
    T, n_states = gamma.shape

    # Check probability constraints
    gamma_violations = (gamma < 0).sum() + (gamma > 1).sum()
    gamma_sum_violations = np.abs(gamma.sum(axis=1) - 1.0).max()

    xi_joint_violations = (xi_joint < 0).sum() + (xi_joint > 1).sum()

    # Check consistency: gamma[t] should equal xi_joint[t].sum(axis=1)
    consistency_errors = np.abs(
        gamma[:-1] - xi_joint.sum(axis=2)
    ).max()

    # Compare filtered vs smoothed (should be similar, smoothed more confident)
    filter_smoother_diff = np.abs(gamma - xi).max()

    diagnostics = {
        'gamma_violations': gamma_violations,
        'gamma_max_sum_violation': gamma_sum_violations,
        'xi_joint_violations': xi_joint_violations,
        'max_consistency_error': consistency_errors,
        'max_filter_smoother_diff': filter_smoother_diff,
        'has_warnings': (
            gamma_violations > 0 or
            consistency_errors > 1e-6 or
            gamma_sum_violations > 1e-6
        )
    }

    if diagnostics['has_warnings']:
        logger.warning(
            f"[WARN] Smoother stability issues detected:\n"
            f"  Gamma violations: {gamma_violations}\n"
            f"  Max sum violation: {gamma_sum_violations:.6f}\n"
            f"  Max consistency error: {consistency_errors:.6f}\n"
            f"  Consider using log-space smoother"
        )

    return diagnostics
