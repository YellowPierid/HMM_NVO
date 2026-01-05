"""
Time-Varying Transition Probability Hidden Markov Model (TVTP-HMM)

Main implementation class that combines:
- Student-t emission distributions
- TVTP transition probabilities
- Hamilton filter / Kim smoother inference
- EM algorithm with barrier penalty for mean ordering

Author: TVTP-HMM Implementation
Date: January 2026
"""

import numpy as np
from typing import Tuple, Dict, Optional
from scipy.optimize import minimize
import logging

from models.emissions import StudentTEmission, GaussianEmission
from models.transitions import TVTPTransition, ConstantTransition
from inference.hamilton_filter import hamilton_filter, hamilton_filter_numba
from inference.smoother import kim_smoother, forward_backward
from inference.viterbi import viterbi_decode

logger = logging.getLogger(__name__)


class TVTPHMM:
    """
    Time-Varying Transition Probability Hidden Markov Model.

    Key features:
    - Transition probabilities depend on observable covariates
    - Student-t emissions capture heavy tails in returns
    - Mean ordering constraint (Bull > Neutral > Bear)
    - EM algorithm with barrier penalty
    """

    def __init__(
        self,
        n_states: int = 3,
        n_features: int = 6,
        emission_type: str = 'student_t',
        init_strategy: str = 'diagonal',
        random_state: int = 42
    ):
        """
        Initialize TVTP-HMM.

        Args:
            n_states: Number of hidden states (default: 3 for Bull/Neutral/Bear)
            n_features: Number of covariates (excluding intercept)
            emission_type: 'student_t' or 'gaussian'
            init_strategy: 'diagonal' or 'uniform' for transition initialization
            random_state: Random seed for reproducibility
        """
        self.n_states = n_states
        self.n_features = n_features
        self.emission_type = emission_type
        self.random_state = random_state

        np.random.seed(random_state)

        # Initialize components
        self.transitions = TVTPTransition(n_states, n_features, init_strategy)

        if emission_type == 'student_t':
            self.emissions = StudentTEmission(n_states)
        elif emission_type == 'gaussian':
            self.emissions = GaussianEmission(n_states)
        else:
            raise ValueError(f"Unknown emission type: {emission_type}")

        # Initial state distribution (learnable)
        self.pi = np.ones(n_states) / n_states

        # Fitting metadata
        self.is_fitted = False
        self.log_likelihood_ = None
        self.aic_ = None
        self.bic_ = None
        self.n_iter_ = 0

        # Mean ordering constraint
        self.enforce_mean_ordering = True
        self.barrier_weight = 100.0  # Penalty weight for constraint violation

        logger.info(
            f"[INFO] Initialized TVTP-HMM: {n_states} states, "
            f"{n_features} features, {emission_type} emissions"
        )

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
        Fit TVTP-HMM via EM algorithm.

        Args:
            returns: (T,) array of log returns
            covariates: (T, n_features) covariate matrix
            max_iter: Maximum iterations
            tol: Convergence tolerance
            method: 'em' for EM algorithm
            verbose: Print progress

        Returns:
            self: Fitted model
        """
        if method != 'em':
            raise NotImplementedError(f"Method {method} not implemented, use 'em'")

        T = len(returns)
        prev_ll = -np.inf

        if verbose:
            logger.info(f"[INFO] Starting EM algorithm: max_iter={max_iter}, tol={tol}")

        for iteration in range(max_iter):
            # E-step: Compute posteriors
            xi, gamma, xi_joint, log_likelihood = forward_backward(
                returns, covariates, self.transitions, self.emissions, self.pi
            )

            # Apply barrier penalty for mean ordering constraint
            if self.enforce_mean_ordering:
                penalty = self._compute_mean_ordering_penalty()
                log_likelihood -= penalty

                if penalty > 0 and verbose and iteration % 10 == 0:
                    logger.warning(
                        f"[WARN] Iteration {iteration}: Mean ordering violated, "
                        f"penalty={penalty:.2f}"
                    )

            # Check convergence
            if abs(log_likelihood - prev_ll) < tol:
                if verbose:
                    logger.info(f"[SUCCESS] Converged at iteration {iteration}")
                break
            prev_ll = log_likelihood

            # M-step: Update parameters
            self._m_step(returns, covariates, gamma, xi_joint)

            # Enforce mean ordering after M-step
            if self.enforce_mean_ordering:
                self._enforce_mean_ordering()

            if verbose and iteration % 10 == 0:
                logger.info(f"[INFO] Iteration {iteration}: LL = {log_likelihood:.4f}")

        # Store results
        self.log_likelihood_ = log_likelihood
        self.n_iter_ = iteration + 1
        self._compute_information_criteria(returns)
        self.is_fitted = True

        if verbose:
            logger.info(
                f"[SUCCESS] Fitting complete: LL={log_likelihood:.4f}, "
                f"AIC={self.aic_:.2f}, BIC={self.bic_:.2f}"
            )

        return self

    def _m_step(
        self,
        returns: np.ndarray,
        covariates: np.ndarray,
        gamma: np.ndarray,
        xi_joint: np.ndarray
    ):
        """
        M-step: Update all parameters.

        Args:
            returns: Observations
            covariates: Covariates
            gamma: Smoothed state probabilities
            xi_joint: Joint state probabilities
        """
        # Update emission parameters
        self.emissions.update_from_posteriors(returns, gamma)

        # Update transition weights (gradient step)
        grad_W = self._compute_transition_gradients(covariates, gamma, xi_joint)
        learning_rate = 0.01
        self.transitions.W += learning_rate * grad_W

        # Update initial distribution
        self.pi = gamma[0] / gamma[0].sum()

    def _compute_transition_gradients(
        self,
        covariates: np.ndarray,
        gamma: np.ndarray,
        xi_joint: np.ndarray
    ) -> np.ndarray:
        """
        Compute gradients for transition weights.

        Uses score function: grad log P(S_{t+1} | S_t, Z_{t+1})

        Args:
            covariates: (T, n_features) covariates
            gamma: (T, n_states) smoothed probabilities
            xi_joint: (T-1, n_states, n_states) joint probabilities

        Returns:
            Gradient of W (same shape as W)
        """
        T = len(covariates)
        grad_W = np.zeros_like(self.transitions.W)

        for t in range(T-1):
            Z_aug = self.transitions._add_intercept(covariates[t+1])
            A_t1 = self.transitions.get_transition_matrix(covariates[t+1])

            for i in range(self.n_states):
                for j in range(self.n_states):
                    # Gradient of log softmax:
                    # d/dw_ij log P(j|i,Z) = Z * (I[j] - P(j|i,Z))
                    # Weighted by posterior P(S_t=i, S_{t+1}=j | data)

                    # Expected indicator
                    posterior_weight = xi_joint[t, i, :].sum()
                    indicator = 1.0 if xi_joint[t, i, j] > 0.01 else 0.0

                    # Gradient contribution
                    grad_W[i, j, :] += (
                        posterior_weight *
                        Z_aug * (indicator - A_t1[i, j])
                    )

        return grad_W

    def _compute_mean_ordering_penalty(self) -> float:
        """
        Compute barrier penalty for mean ordering constraint.

        Constraint: mu[0] > mu[1] > mu[2] (Bull > Neutral > Bear)

        Returns:
            Penalty value (0 if satisfied, large if violated)
        """
        penalty = 0.0

        # Check mu[0] > mu[1]
        if self.emissions.mu[0] <= self.emissions.mu[1]:
            violation = self.emissions.mu[1] - self.emissions.mu[0] + 1e-4
            penalty += self.barrier_weight * violation ** 2

        # Check mu[1] > mu[2]
        if self.emissions.mu[1] <= self.emissions.mu[2]:
            violation = self.emissions.mu[2] - self.emissions.mu[1] + 1e-4
            penalty += self.barrier_weight * violation ** 2

        return penalty

    def _enforce_mean_ordering(self):
        """
        Enforce mean ordering constraint by projection.

        If constraint is violated, adjust means minimally to satisfy it.
        """
        # Ensure mu[0] > mu[1]
        if self.emissions.mu[0] <= self.emissions.mu[1]:
            avg = (self.emissions.mu[0] + self.emissions.mu[1]) / 2
            self.emissions.mu[0] = avg + 1e-4
            self.emissions.mu[1] = avg - 1e-4

        # Ensure mu[1] > mu[2]
        if self.emissions.mu[1] <= self.emissions.mu[2]:
            avg = (self.emissions.mu[1] + self.emissions.mu[2]) / 2
            self.emissions.mu[1] = avg + 1e-4
            self.emissions.mu[2] = avg - 1e-4

    def _compute_information_criteria(self, returns: np.ndarray):
        """Compute AIC and BIC."""
        T = len(returns)
        k = self.transitions.n_params + self.emissions.n_params + self.n_states

        self.aic_ = 2 * k - 2 * self.log_likelihood_
        self.bic_ = k * np.log(T) - 2 * self.log_likelihood_

    def predict_proba(
        self,
        returns: np.ndarray,
        covariates: np.ndarray,
        use_smoother: bool = False
    ) -> np.ndarray:
        """
        Predict regime probabilities.

        Args:
            returns: (T,) observations
            covariates: (T, n_features) covariates
            use_smoother: If True, return smoothed probabilities (more accurate)

        Returns:
            (T, n_states) state probabilities
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")

        if use_smoother:
            xi, gamma, _, _ = forward_backward(
                returns, covariates, self.transitions, self.emissions, self.pi
            )
            return gamma
        else:
            xi, _ = hamilton_filter(
                returns, covariates, self.transitions, self.emissions, self.pi
            )
            return xi

    def predict(
        self,
        returns: np.ndarray,
        covariates: np.ndarray,
        method: str = 'filter'
    ) -> np.ndarray:
        """
        Predict most likely regime at each time.

        Args:
            returns: (T,) observations
            covariates: (T, n_features) covariates
            method: 'filter', 'smoother', or 'viterbi'

        Returns:
            (T,) array of predicted states
        """
        if method == 'viterbi':
            states, _ = viterbi_decode(
                returns, covariates, self.transitions, self.emissions, self.pi
            )
            return states
        elif method == 'smoother':
            proba = self.predict_proba(returns, covariates, use_smoother=True)
            return np.argmax(proba, axis=1)
        else:  # filter
            proba = self.predict_proba(returns, covariates, use_smoother=False)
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
        xi = self.predict_proba(returns, covariates, use_smoother=False)
        current_probs = xi[-1]

        # Get transition matrix for future covariates
        A_future = self.transitions.get_transition_matrix(future_covariates)

        # P(regime change) = sum_i P(S_t=i) * P(S_{t+1}!=i | S_t=i)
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

        Args:
            returns: Historical returns
            covariates: Historical covariates
            scenarios: Dict mapping scenario name to future covariates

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

    def summary(self, covariates: Optional[np.ndarray] = None) -> str:
        """
        Return human-readable summary of fitted model.

        Args:
            covariates: Optional covariates for transition matrix summary

        Returns:
            Formatted summary string
        """
        lines = ["=" * 60]
        lines.append("TVTP-HMM Model Summary")
        lines.append("=" * 60)

        lines.append(f"\nModel Configuration:")
        lines.append(f"  Number of states: {self.n_states}")
        lines.append(f"  Number of features: {self.n_features}")
        lines.append(f"  Emission type: {self.emission_type}")
        lines.append(f"  Fitted: {self.is_fitted}")

        if self.is_fitted:
            lines.append(f"\nFitting Results:")
            lines.append(f"  Log-likelihood: {self.log_likelihood_:.4f}")
            lines.append(f"  AIC: {self.aic_:.2f}")
            lines.append(f"  BIC: {self.bic_:.2f}")
            lines.append(f"  Iterations: {self.n_iter_}")

            lines.append(f"\n{self.emissions.summary()}")

            lines.append(f"\n{self.transitions.summary(covariates)}")

            lines.append(f"\nInitial State Distribution:")
            state_names = ["Bull", "Neutral", "Bear"][:self.n_states]
            for s in range(self.n_states):
                name = state_names[s] if s < len(state_names) else f"S{s}"
                lines.append(f"  {name}: {self.pi[s]:.4f}")

        lines.append("=" * 60)

        return "\n".join(lines)

    def get_parameters(self) -> Dict:
        """
        Get all model parameters as dictionary.

        Returns:
            Dictionary with all parameters
        """
        return {
            'transitions': self.transitions.W.copy(),
            'emissions_mu': self.emissions.mu.copy(),
            'emissions_sigma': self.emissions.sigma.copy(),
            'emissions_nu': getattr(self.emissions, 'nu', None),
            'pi': self.pi.copy(),
            'log_likelihood': self.log_likelihood_,
            'aic': self.aic_,
            'bic': self.bic_,
            'n_iter': self.n_iter_
        }
