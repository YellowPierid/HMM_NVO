"""
Time-Varying Transition Probability (TVTP) Module

Implements softmax-based transition probabilities that depend on observable covariates:
P(S_t = j | S_{t-1} = i, Z_t) = softmax(W[i] @ Z_t)[j]

Author: TVTP-HMM Implementation
Date: January 2026
"""

import numpy as np
from scipy.special import softmax
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class TVTPTransition:
    """
    Time-Varying Transition Probability module.

    Key innovation: Transition probabilities depend on observable covariates,
    enabling incorporation of VIX, sector signals, and competitor dynamics.

    Mathematical formulation:
        P(S_t = j | S_{t-1} = i, Z_t) = exp(w_ij' Z_t) / sum_k exp(w_ik' Z_t)

    Where:
        - Z_t = [1, z_1t, z_2t, ..., z_Kt]' (includes intercept)
        - w_ij = weight vector for transition i -> j
        - K = number of covariates
    """

    def __init__(
        self,
        n_states: int,
        n_features: int,
        init_strategy: str = 'diagonal'
    ):
        """
        Initialize TVTP transition module.

        Args:
            n_states: Number of hidden states
            n_features: Number of covariates (excluding intercept)
            init_strategy: Initialization strategy ('diagonal', 'uniform', 'random')
        """
        self.n_states = n_states
        self.n_features = n_features + 1  # +1 for intercept

        # Weight matrix: (n_states, n_states, n_features+1)
        # W[i, j, :] are weights for P(j | i, Z)
        self.W = np.zeros((n_states, n_states, self.n_features))

        # Initialize weights
        self._initialize_weights(init_strategy)

        logger.info(
            f"[INFO] Initialized TVTP transition module: "
            f"{n_states} states, {n_features} features, strategy={init_strategy}"
        )

    def _initialize_weights(self, strategy: str):
        """
        Initialize weight matrix based on strategy.

        Args:
            strategy: Initialization strategy
                - 'diagonal': Favor staying in current state
                - 'uniform': Equal probability for all transitions
                - 'random': Small random weights
        """
        if strategy == 'diagonal':
            # Initialize with diagonal preference (states persist)
            for i in range(self.n_states):
                # Intercept term favors staying in state i
                self.W[i, i, 0] = 2.0
                # Other states start with zero intercept
                for j in range(self.n_states):
                    if i != j:
                        self.W[i, j, 0] = -0.5

            # Small random initialization for covariate weights
            np.random.seed(42)
            self.W[:, :, 1:] = np.random.normal(0, 0.1, (self.n_states, self.n_states, self.n_features - 1))

        elif strategy == 'uniform':
            # All transitions equally likely (zero intercepts)
            self.W[:, :, 0] = 0.0
            # Small random covariate weights
            np.random.seed(42)
            self.W[:, :, 1:] = np.random.normal(0, 0.1, (self.n_states, self.n_states, self.n_features - 1))

        elif strategy == 'random':
            # Fully random initialization
            np.random.seed(42)
            self.W = np.random.normal(0, 0.5, (self.n_states, self.n_states, self.n_features))

        else:
            raise ValueError(f"Unknown initialization strategy: {strategy}")

    def _add_intercept(self, Z: np.ndarray) -> np.ndarray:
        """
        Add intercept column to covariate matrix.

        Args:
            Z: Covariate vector/matrix

        Returns:
            Augmented covariate matrix with intercept
        """
        # Ensure Z is at least 1-d (handles scalar case for single feature)
        Z = np.atleast_1d(Z)

        if Z.ndim == 1:
            # Single observation: (n_features,) -> (n_features+1,)
            return np.concatenate([[1.0], Z])
        else:
            # Multiple observations: (T, n_features) -> (T, n_features+1)
            ones = np.ones((Z.shape[0], 1))
            return np.hstack([ones, Z])

    def get_transition_matrix(self, Z_t: np.ndarray) -> np.ndarray:
        """
        Compute transition matrix for given covariates.

        Args:
            Z_t: Covariate vector at time t (n_features,)

        Returns:
            A_t: Transition matrix (n_states, n_states)
                 A_t[i, j] = P(S_t = j | S_{t-1} = i, Z_t)
        """
        Z_aug = self._add_intercept(Z_t)
        A_t = np.zeros((self.n_states, self.n_states))

        for i in range(self.n_states):
            # Compute logits for all transitions from state i
            logits = self.W[i] @ Z_aug  # (n_states,)
            # Apply softmax to get probabilities
            A_t[i] = softmax(logits)

        return A_t

    def get_transition_prob(
        self,
        from_state: int,
        to_state: int,
        Z_t: np.ndarray
    ) -> float:
        """
        Get specific transition probability.

        Args:
            from_state: Source state
            to_state: Destination state
            Z_t: Covariate vector

        Returns:
            P(to_state | from_state, Z_t)
        """
        A_t = self.get_transition_matrix(Z_t)
        return A_t[from_state, to_state]

    def get_average_transition_matrix(self, covariates: np.ndarray) -> np.ndarray:
        """
        Compute average transition matrix over all time steps.

        Useful for interpretation and comparison with constant-transition HMM.

        Args:
            covariates: (T, n_features) covariate matrix

        Returns:
            Average transition matrix (n_states, n_states)
        """
        T = covariates.shape[0]
        A_avg = np.zeros((self.n_states, self.n_states))

        for t in range(T):
            A_t = self.get_transition_matrix(covariates[t])
            A_avg += A_t

        return A_avg / T

    def get_params(self) -> np.ndarray:
        """
        Flatten parameters for optimization.

        Returns:
            Flattened weight matrix
        """
        return self.W.flatten()

    def set_params(self, params: np.ndarray):
        """
        Set parameters from flattened array.

        Args:
            params: Flattened weight matrix
        """
        self.W = params.reshape(self.n_states, self.n_states, self.n_features)

    @property
    def n_params(self) -> int:
        """Number of free parameters."""
        return self.n_states * self.n_states * self.n_features

    def summary(
        self,
        covariates: Optional[np.ndarray] = None,
        feature_names: Optional[list] = None
    ) -> str:
        """
        Return human-readable summary of transition parameters.

        Args:
            covariates: Optional covariate matrix for average transition matrix
            feature_names: Optional feature names for interpretation

        Returns:
            Formatted string with parameter values
        """
        lines = ["TVTP Transition Parameters:"]
        lines.append(f"  Number of states: {self.n_states}")
        lines.append(f"  Number of features: {self.n_features - 1} (+ intercept)")
        lines.append(f"  Total parameters: {self.n_params}")

        if covariates is not None:
            lines.append("\nAverage Transition Matrix:")
            A_avg = self.get_average_transition_matrix(covariates)
            state_names = ["Bull", "Neutral", "Bear"][:self.n_states]

            for i in range(self.n_states):
                from_name = state_names[i] if i < len(state_names) else f"S{i}"
                row_str = f"  {from_name} -> "
                for j in range(self.n_states):
                    to_name = state_names[j] if j < len(state_names) else f"S{j}"
                    row_str += f"{to_name}:{A_avg[i, j]:.3f} "
                lines.append(row_str)

        # Show weight matrix structure (intercepts only)
        lines.append("\nIntercept Weights (W[:, :, 0]):")
        for i in range(self.n_states):
            state_name = ["Bull", "Neutral", "Bear"][i] if i < 3 else f"S{i}"
            row_str = f"  {state_name}: "
            for j in range(self.n_states):
                row_str += f"{self.W[i, j, 0]:+.3f} "
            lines.append(row_str)

        if feature_names is not None and len(feature_names) == self.n_features - 1:
            lines.append("\nFeature Weights (selected features):")
            # Show weights for most important features
            for feat_idx, feat_name in enumerate(feature_names[:3]):  # Top 3 features
                lines.append(f"  {feat_name}:")
                for i in range(self.n_states):
                    state_name = ["Bull", "Neutral", "Bear"][i] if i < 3 else f"S{i}"
                    row_str = f"    {state_name} -> "
                    for j in range(self.n_states):
                        row_str += f"{self.W[i, j, feat_idx + 1]:+.3f} "
                    lines.append(row_str)

        return "\n".join(lines)


class ConstantTransition:
    """
    Constant transition probability (classical HMM).

    Provided for comparison. No covariate dependence.
    P(S_t = j | S_{t-1} = i) = A[i, j]
    """

    def __init__(self, n_states: int, init_strategy: str = 'uniform'):
        """
        Initialize constant transition matrix.

        Args:
            n_states: Number of hidden states
            init_strategy: 'uniform' or 'diagonal'
        """
        self.n_states = n_states

        if init_strategy == 'uniform':
            # Equal probability for all transitions
            self.A = np.ones((n_states, n_states)) / n_states
        elif init_strategy == 'diagonal':
            # Favor staying in current state (0.7 stay, 0.3 transition)
            self.A = np.eye(n_states) * 0.7
            self.A += (1 - np.eye(n_states)) * 0.3 / (n_states - 1)
        else:
            raise ValueError(f"Unknown initialization strategy: {init_strategy}")

    def get_transition_matrix(self, Z_t: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Return constant transition matrix.

        Args:
            Z_t: Ignored (for API compatibility with TVTP)

        Returns:
            Constant transition matrix A
        """
        return self.A

    def update_from_posteriors(self, xi_joint: np.ndarray):
        """
        Update transition matrix from joint posteriors.

        Args:
            xi_joint: (T-1, n_states, n_states) joint smoothed probabilities
        """
        # A[i, j] = sum_t P(S_t=i, S_{t+1}=j) / sum_t P(S_t=i)
        numerator = xi_joint.sum(axis=0)
        denominator = xi_joint.sum(axis=(0, 2))

        for i in range(self.n_states):
            if denominator[i] > 1e-8:
                self.A[i] = numerator[i] / denominator[i]
            # Ensure valid probability distribution
            self.A[i] = np.maximum(self.A[i], 1e-8)
            self.A[i] /= self.A[i].sum()

    def get_params(self) -> np.ndarray:
        """Flatten parameters."""
        # Use log-transform to ensure unconstrained optimization
        # Represent as log-probabilities, then softmax to recover A
        return np.log(self.A + 1e-10).flatten()

    def set_params(self, params: np.ndarray):
        """Set parameters from flattened array."""
        log_A = params.reshape(self.n_states, self.n_states)
        # Apply softmax row-wise to ensure valid probability distribution
        self.A = np.zeros_like(log_A)
        for i in range(self.n_states):
            self.A[i] = softmax(log_A[i])

    @property
    def n_params(self) -> int:
        """Number of free parameters."""
        return self.n_states * self.n_states

    def summary(self) -> str:
        """Return human-readable summary."""
        lines = ["Constant Transition Matrix:"]
        state_names = ["Bull", "Neutral", "Bear"][:self.n_states]

        for i in range(self.n_states):
            from_name = state_names[i] if i < len(state_names) else f"S{i}"
            row_str = f"  {from_name} -> "
            for j in range(self.n_states):
                to_name = state_names[j] if j < len(state_names) else f"S{j}"
                row_str += f"{to_name}:{self.A[i, j]:.3f} "
            lines.append(row_str)

        return "\n".join(lines)
