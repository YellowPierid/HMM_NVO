"""
Viterbi Algorithm for TVTP-HMM

Computes the most likely state sequence (as opposed to marginal probabilities).

Author: TVTP-HMM Implementation
Date: January 2026
"""

import numpy as np
from typing import Tuple
import logging

logger = logging.getLogger(__name__)


def viterbi_decode(
    observations: np.ndarray,
    covariates: np.ndarray,
    transitions,
    emissions,
    pi: np.ndarray
) -> Tuple[np.ndarray, float]:
    """
    Viterbi algorithm for most likely state sequence.

    Finds: argmax_{s_1:T} P(S_1:T | y_1:T, Z_1:T)

    Args:
        observations: (T,) observations
        covariates: (T, n_features) covariates
        transitions: Transition object
        emissions: Emission object
        pi: (n_states,) initial distribution

    Returns:
        states: (T,) most likely state sequence
        log_prob: Log probability of most likely path
    """
    T = len(observations)
    n_states = len(pi)

    # Viterbi variables (log-space for numerical stability)
    delta = np.zeros((T, n_states))
    psi = np.zeros((T, n_states), dtype=int)

    # Initialize at t=0
    for s in range(n_states):
        log_emission = emissions.log_prob(observations[0], s)
        delta[0, s] = np.log(pi[s] + 1e-300) + log_emission

    # Forward pass (t=1, ..., T-1)
    for t in range(1, T):
        # Get transition matrix
        A_t = transitions.get_transition_matrix(covariates[t])
        log_A_t = np.log(A_t + 1e-300)

        for j in range(n_states):
            # Find most likely previous state
            candidates = delta[t-1] + log_A_t[:, j]
            psi[t, j] = np.argmax(candidates)
            max_log_prob = candidates[psi[t, j]]

            # Update
            log_emission = emissions.log_prob(observations[t], j)
            delta[t, j] = max_log_prob + log_emission

    # Backtracking
    states = np.zeros(T, dtype=int)
    states[-1] = np.argmax(delta[-1])
    log_prob = delta[-1, states[-1]]

    for t in range(T-2, -1, -1):
        states[t] = psi[t+1, states[t+1]]

    return states, log_prob
