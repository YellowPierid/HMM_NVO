"""
Synthetic TVTP-HMM data generator for testing.

Generates synthetic data from known TVTP-HMM parameters for:
- Unit testing parameter recovery
- Validating inference algorithms
- Benchmarking performance
"""

import numpy as np
from typing import Tuple, Optional, Dict
from scipy.special import softmax
from scipy.stats import t as student_t, norm


class SyntheticTVTPGenerator:
    """
    Generate synthetic data from a TVTP-HMM.

    Allows specification of:
    - Emission parameters (Gaussian or Student-t)
    - Transition weight matrix for TVTP
    - Number of states and covariates
    """

    def __init__(
        self,
        n_states: int = 3,
        n_features: int = 2,
        emission_type: str = 'gaussian',
        random_state: Optional[int] = None
    ):
        """
        Initialize synthetic data generator.

        Args:
            n_states: Number of hidden states
            n_features: Number of covariates
            emission_type: 'gaussian' or 'student_t'
            random_state: Random seed for reproducibility
        """
        self.n_states = n_states
        self.n_features = n_features
        self.emission_type = emission_type
        self.rng = np.random.RandomState(random_state)

        # Default parameters (can be overridden)
        self._init_default_parameters()

    def _init_default_parameters(self):
        """Initialize default TVTP-HMM parameters."""
        # Emission parameters (Bull/Neutral/Bear)
        if self.n_states == 3:
            self.mus = np.array([0.001, 0.0, -0.001])  # Bull > Neutral > Bear
            self.sigmas = np.array([0.01, 0.012, 0.015])  # Bear more volatile
            if self.emission_type == 'student_t':
                self.nus = np.array([10.0, 6.0, 4.0])  # Bear has heavier tails
        else:
            # Generic: increasing means
            self.mus = np.linspace(0.002, -0.002, self.n_states)
            self.sigmas = np.linspace(0.01, 0.015, self.n_states)
            if self.emission_type == 'student_t':
                self.nus = np.linspace(10, 4, self.n_states)

        # Transition weights W: (n_states, n_states, n_features+1)
        # Initialize with small random weights
        self.W = self.rng.randn(self.n_states, self.n_states, self.n_features + 1) * 0.5

        # Set diagonal to be higher (persistence)
        for i in range(self.n_states):
            self.W[i, i, -1] = 2.0  # Higher intercept for staying in state

        # Initial state distribution (uniform)
        self.pi = np.ones(self.n_states) / self.n_states

    def set_emission_params(
        self,
        mus: np.ndarray,
        sigmas: np.ndarray,
        nus: Optional[np.ndarray] = None
    ):
        """
        Set emission parameters.

        Args:
            mus: Mean parameters (n_states,)
            sigmas: Scale parameters (n_states,)
            nus: Degrees of freedom for Student-t (n_states,), optional
        """
        self.mus = mus
        self.sigmas = sigmas
        if nus is not None:
            self.nus = nus

    def set_transition_weights(self, W: np.ndarray):
        """
        Set transition weight matrix.

        Args:
            W: Weight matrix (n_states, n_states, n_features+1)
        """
        self.W = W

    def set_initial_distribution(self, pi: np.ndarray):
        """
        Set initial state distribution.

        Args:
            pi: Initial probabilities (n_states,)
        """
        self.pi = pi

    def generate_covariates(self, T: int) -> np.ndarray:
        """
        Generate synthetic covariates.

        Args:
            T: Number of timesteps

        Returns:
            Covariates (T, n_features)
        """
        # Generate AR(1) covariates with persistence
        covariates = np.zeros((T, self.n_features))

        for k in range(self.n_features):
            phi = 0.7  # AR(1) coefficient
            sigma_cov = 1.0

            covariates[0, k] = self.rng.randn() * sigma_cov
            for t in range(1, T):
                covariates[t, k] = phi * covariates[t - 1, k] + self.rng.randn() * sigma_cov

            # Standardize
            covariates[:, k] = (covariates[:, k] - covariates[:, k].mean()) / covariates[:, k].std()

        return covariates

    def compute_transition_probs(self, covariates: np.ndarray) -> np.ndarray:
        """
        Compute time-varying transition probabilities.

        Args:
            covariates: Covariate matrix (T, n_features)

        Returns:
            Transition probabilities (T, n_states, n_states)
        """
        T = len(covariates)

        # Add intercept
        Z = np.column_stack([covariates, np.ones(T)])  # (T, n_features+1)

        # Compute logits: logits[t, i, j] = W[i, j] @ Z[t]
        trans_probs = np.zeros((T, self.n_states, self.n_states))

        for t in range(T):
            for i in range(self.n_states):
                logits = self.W[i] @ Z[t]  # (n_states,)
                trans_probs[t, i] = softmax(logits)

        return trans_probs

    def generate_states(
        self,
        T: int,
        covariates: np.ndarray,
        trans_probs: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Generate hidden state sequence.

        Args:
            T: Number of timesteps
            covariates: Covariate matrix (T, n_features)
            trans_probs: Pre-computed transition probabilities (T, n_states, n_states)

        Returns:
            State sequence (T,)
        """
        if trans_probs is None:
            trans_probs = self.compute_transition_probs(covariates)

        states = np.zeros(T, dtype=int)

        # Sample initial state
        states[0] = self.rng.choice(self.n_states, p=self.pi)

        # Sample subsequent states
        for t in range(1, T):
            prev_state = states[t - 1]
            trans_prob_t = trans_probs[t - 1, prev_state]  # P(S_t | S_{t-1})
            states[t] = self.rng.choice(self.n_states, p=trans_prob_t)

        return states

    def generate_emissions(self, states: np.ndarray) -> np.ndarray:
        """
        Generate observations from emission distributions.

        Args:
            states: State sequence (T,)

        Returns:
            Observations (T,)
        """
        T = len(states)
        observations = np.zeros(T)

        for t in range(T):
            s = states[t]
            mu = self.mus[s]
            sigma = self.sigmas[s]

            if self.emission_type == 'gaussian':
                observations[t] = self.rng.normal(mu, sigma)
            elif self.emission_type == 'student_t':
                nu = self.nus[s]
                observations[t] = student_t.rvs(df=nu, loc=mu, scale=sigma, random_state=self.rng)
            else:
                raise ValueError(f"Unknown emission type: {self.emission_type}")

        return observations

    def generate(self, T: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate complete synthetic TVTP-HMM dataset.

        Args:
            T: Number of timesteps

        Returns:
            Tuple of (observations, covariates, states, trans_probs)
        """
        # Generate covariates
        covariates = self.generate_covariates(T)

        # Compute transition probabilities
        trans_probs = self.compute_transition_probs(covariates)

        # Generate states
        states = self.generate_states(T, covariates, trans_probs)

        # Generate observations
        observations = self.generate_emissions(states)

        return observations, covariates, states, trans_probs

    def get_true_parameters(self) -> Dict[str, np.ndarray]:
        """
        Return true parameters used for generation.

        Returns:
            Dictionary with all true parameters
        """
        params = {
            'mus': self.mus,
            'sigmas': self.sigmas,
            'W': self.W,
            'pi': self.pi
        }

        if self.emission_type == 'student_t':
            params['nus'] = self.nus

        return params


def generate_simple_tvtp_data(
    T: int = 1000,
    n_states: int = 3,
    n_features: int = 2,
    emission_type: str = 'student_t',
    random_state: Optional[int] = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """
    Convenience function to generate synthetic TVTP-HMM data.

    Args:
        T: Number of timesteps
        n_states: Number of states
        n_features: Number of covariates
        emission_type: 'gaussian' or 'student_t'
        random_state: Random seed

    Returns:
        Tuple of (observations, covariates, states, true_params)
    """
    generator = SyntheticTVTPGenerator(
        n_states=n_states,
        n_features=n_features,
        emission_type=emission_type,
        random_state=random_state
    )

    observations, covariates, states, trans_probs = generator.generate(T)
    true_params = generator.get_true_parameters()

    return observations, covariates, states, true_params


def generate_constant_transition_data(
    T: int = 1000,
    n_states: int = 3,
    emission_type: str = 'gaussian',
    random_state: Optional[int] = 42
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """
    Generate data from constant-transition HMM (no covariates).

    Args:
        T: Number of timesteps
        n_states: Number of states
        emission_type: 'gaussian' or 'student_t'
        random_state: Random seed

    Returns:
        Tuple of (observations, states, true_params)
    """
    rng = np.random.RandomState(random_state)

    # Define emission parameters
    if n_states == 3:
        mus = np.array([0.001, 0.0, -0.001])
        sigmas = np.array([0.01, 0.012, 0.015])
        if emission_type == 'student_t':
            nus = np.array([10.0, 6.0, 4.0])
    else:
        mus = np.linspace(0.002, -0.002, n_states)
        sigmas = np.linspace(0.01, 0.015, n_states)
        if emission_type == 'student_t':
            nus = np.linspace(10, 4, n_states)

    # Define constant transition matrix (diagonal-dominant)
    A = np.array([
        [0.85, 0.10, 0.05],
        [0.10, 0.80, 0.10],
        [0.05, 0.10, 0.85]
    ])

    # Initial distribution
    pi = np.ones(n_states) / n_states

    # Generate states
    states = np.zeros(T, dtype=int)
    states[0] = rng.choice(n_states, p=pi)

    for t in range(1, T):
        prev_state = states[t - 1]
        states[t] = rng.choice(n_states, p=A[prev_state])

    # Generate observations
    observations = np.zeros(T)
    for t in range(T):
        s = states[t]
        mu = mus[s]
        sigma = sigmas[s]

        if emission_type == 'gaussian':
            observations[t] = rng.normal(mu, sigma)
        elif emission_type == 'student_t':
            nu = nus[s]
            observations[t] = student_t.rvs(df=nu, loc=mu, scale=sigma, random_state=rng)

    # True parameters
    true_params = {
        'mus': mus,
        'sigmas': sigmas,
        'A': A,
        'pi': pi
    }

    if emission_type == 'student_t':
        true_params['nus'] = nus

    return observations, states, true_params
