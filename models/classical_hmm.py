"""
Baseline constant-transition Hidden Markov Model.
Serves as fallback for TVTP-HMM and baseline for likelihood ratio testing.

Custom implementation using EM algorithm (no external HMM library needed).
"""

import numpy as np
from scipy.stats import norm
from typing import Tuple

from config.settings import N_STATES, STATE_NAMES, logger


class ConstantTransitionHMM:
    """
    3-state Gaussian HMM with constant transition matrix.

    Custom EM implementation from scratch.
    Features:
    - Gaussian emissions N(mu_s, sigma_s^2)
    - Constant transition matrix A
    - Forward-backward algorithm for inference
    - EM algorithm for parameter estimation
    """

    def __init__(
        self,
        n_states: int = N_STATES,
        random_state: int = 42,
        max_iter: int = 100,
        tol: float = 1e-6
    ):
        """
        Initialize baseline HMM.

        Args:
            n_states: Number of hidden states (default 3)
            random_state: Random seed for reproducibility
            max_iter: Maximum EM iterations
            tol: Convergence tolerance for log-likelihood
        """
        self.n_states = n_states
        self.random_state = random_state
        self.max_iter = max_iter
        self.tol = tol

        np.random.seed(random_state)

        # Initialize parameters
        self.mu = np.array([0.002, 0.0, -0.002])  # Bull > Neutral > Bear
        self.sigma = np.array([0.01, 0.015, 0.025])  # Increasing volatility
        self.A = np.ones((n_states, n_states)) / n_states  # Uniform transition
        self.pi = np.ones(n_states) / n_states  # Uniform initial

        # Metadata
        self.is_fitted = False
        self.log_likelihood_ = None
        self.aic_ = None
        self.bic_ = None
        self.n_iter_ = 0
        self.converged_ = False

        logger.info(f"Initialized {n_states}-state baseline HMM")

    def _forward_algorithm(self, returns: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Forward algorithm: compute filtered probabilities.

        Args:
            returns: (T,) array of observations

        Returns:
            alpha: (T, n_states) forward probabilities
            log_likelihood: scalar log-likelihood
        """
        T = len(returns)
        alpha = np.zeros((T, self.n_states))
        log_likelihood = 0.0

        # Initialize: alpha_0(s) = pi(s) * p(y_0 | s)
        for s in range(self.n_states):
            alpha[0, s] = self.pi[s] * norm.pdf(returns[0], self.mu[s], self.sigma[s])

        # Normalize and accumulate log-likelihood
        c0 = alpha[0].sum()
        alpha[0] /= c0
        log_likelihood += np.log(c0)

        # Forward recursion
        for t in range(1, T):
            for j in range(self.n_states):
                # Sum over previous states
                alpha[t, j] = sum(
                    alpha[t-1, i] * self.A[i, j] * norm.pdf(returns[t], self.mu[j], self.sigma[j])
                    for i in range(self.n_states)
                )

            # Normalize
            ct = alpha[t].sum()
            if ct > 0:
                alpha[t] /= ct
                log_likelihood += np.log(ct)
            else:
                # Numerical underflow protection
                alpha[t] = 1.0 / self.n_states
                log_likelihood += -100  # Penalty

        return alpha, log_likelihood

    def _backward_algorithm(self, returns: np.ndarray) -> np.ndarray:
        """
        Backward algorithm: compute backward probabilities.

        Args:
            returns: (T,) array of observations

        Returns:
            beta: (T, n_states) backward probabilities (normalized)
        """
        T = len(returns)
        beta = np.zeros((T, self.n_states))

        # Initialize: beta_T(s) = 1
        beta[-1] = 1.0

        # Backward recursion
        for t in range(T-2, -1, -1):
            for i in range(self.n_states):
                beta[t, i] = sum(
                    self.A[i, j] * norm.pdf(returns[t+1], self.mu[j], self.sigma[j]) * beta[t+1, j]
                    for j in range(self.n_states)
                )

            # Normalize
            total = beta[t].sum()
            if total > 0:
                beta[t] /= total
            else:
                beta[t] = 1.0 / self.n_states

        return beta

    def _e_step(self, returns: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        E-step: Compute posteriors gamma and xi.

        Args:
            returns: (T,) array of observations

        Returns:
            gamma: (T, n_states) P(S_t | data)
            xi: (T-1, n_states, n_states) P(S_t, S_{t+1} | data)
            log_likelihood: scalar
        """
        T = len(returns)

        # Forward-backward
        alpha, log_likelihood = self._forward_algorithm(returns)
        beta = self._backward_algorithm(returns)

        # Gamma: P(S_t | data) = alpha(t) * beta(t)
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True)  # Normalize

        # Xi: P(S_t=i, S_{t+1}=j | data)
        xi = np.zeros((T-1, self.n_states, self.n_states))
        for t in range(T-1):
            for i in range(self.n_states):
                for j in range(self.n_states):
                    xi[t, i, j] = (
                        alpha[t, i] *
                        self.A[i, j] *
                        norm.pdf(returns[t+1], self.mu[j], self.sigma[j]) *
                        beta[t+1, j]
                    )

            # Normalize
            total = xi[t].sum()
            if total > 0:
                xi[t] /= total

        return gamma, xi, log_likelihood

    def _m_step(self, returns: np.ndarray, gamma: np.ndarray, xi: np.ndarray):
        """
        M-step: Update parameters based on posteriors.

        Args:
            returns: (T,) observations
            gamma: (T, n_states) state probabilities
            xi: (T-1, n_states, n_states) joint probabilities
        """
        T = len(returns)

        # Update initial distribution
        self.pi = gamma[0] / gamma[0].sum()

        # Update transition matrix
        for i in range(self.n_states):
            for j in range(self.n_states):
                numerator = xi[:, i, j].sum()
                denominator = gamma[:-1, i].sum()
                self.A[i, j] = numerator / denominator if denominator > 0 else 1.0 / self.n_states

        # Ensure rows sum to 1
        self.A /= self.A.sum(axis=1, keepdims=True)

        # Update emission parameters
        for s in range(self.n_states):
            weights = gamma[:, s]
            total = weights.sum()

            if total > 0:
                # Weighted mean
                self.mu[s] = (weights * returns).sum() / total

                # Weighted std
                sq_diff = (returns - self.mu[s]) ** 2
                self.sigma[s] = np.sqrt((weights * sq_diff).sum() / total)

                # Ensure minimum variance
                self.sigma[s] = max(self.sigma[s], 1e-6)

    def fit(self, returns: np.ndarray, verbose: bool = True) -> 'ConstantTransitionHMM':
        """
        Fit baseline HMM using EM algorithm.

        Args:
            returns: (T,) array of log returns
            verbose: Print convergence info

        Returns:
            self (fitted model)
        """
        if verbose:
            logger.info(f"Fitting baseline HMM on {len(returns)} observations...")

        prev_ll = -np.inf

        for iteration in range(self.max_iter):
            # E-step
            gamma, xi, log_likelihood = self._e_step(returns)

            # Check convergence
            if abs(log_likelihood - prev_ll) < self.tol:
                self.converged_ = True
                self.n_iter_ = iteration + 1
                if verbose:
                    logger.info(f"[SUCCESS] Converged at iteration {iteration + 1}")
                break

            prev_ll = log_likelihood

            # M-step
            self._m_step(returns, gamma, xi)

            if verbose and (iteration + 1) % 10 == 0:
                logger.info(f"Iteration {iteration + 1}: LL = {log_likelihood:.4f}")

        else:
            # Max iterations reached
            self.n_iter_ = self.max_iter
            log_likelihood = prev_ll
            if verbose:
                logger.warning(f"[WARN] Did not converge in {self.max_iter} iterations")

        # Store final log-likelihood
        self.log_likelihood_ = log_likelihood

        # Compute information criteria
        self._compute_information_criteria(returns)

        self.is_fitted = True

        if verbose:
            logger.info(f"Log-likelihood: {self.log_likelihood_:.2f}")
            logger.info(f"AIC: {self.aic_:.2f}, BIC: {self.bic_:.2f}")

        return self

    def _compute_information_criteria(self, returns: np.ndarray):
        """
        Compute AIC and BIC.

        Parameters:
        - Transition matrix: n_states * (n_states - 1) (rows sum to 1)
        - Means: n_states
        - Variances: n_states
        - Initial distribution: n_states - 1 (sum to 1)

        Total: n_states*(n_states-1) + 2*n_states + (n_states-1)
             = n_states^2 + n_states - 1
        """
        T = len(returns)
        k = self.n_states**2 + self.n_states - 1

        self.aic_ = 2 * k - 2 * self.log_likelihood_
        self.bic_ = k * np.log(T) - 2 * self.log_likelihood_

    def predict_proba(self, returns: np.ndarray) -> np.ndarray:
        """
        Predict regime probabilities (filtered).

        Args:
            returns: (T,) array of log returns

        Returns:
            (T, n_states) array of state probabilities
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")

        alpha, _ = self._forward_algorithm(returns)
        return alpha

    def predict(self, returns: np.ndarray) -> np.ndarray:
        """
        Predict most likely regime at each time (MAP estimate).

        Args:
            returns: (T,) array of log returns

        Returns:
            (T,) array of predicted states
        """
        proba = self.predict_proba(returns)
        return np.argmax(proba, axis=1)

    def get_parameters(self) -> dict:
        """
        Get fitted parameters for inspection.

        Returns:
            Dictionary with means, variances, transition matrix, initial probs
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")

        return {
            'means': self.mu,
            'variances': self.sigma ** 2,
            'transition_matrix': self.A,
            'initial_probs': self.pi,
            'state_names': STATE_NAMES[:self.n_states]
        }

    def summary(self) -> str:
        """
        Get formatted summary of fitted model.

        Returns:
            Summary string
        """
        if not self.is_fitted:
            return "Model not fitted"

        params = self.get_parameters()

        summary = f"""
{'='*60}
Baseline Constant-Transition HMM Summary
{'='*60}
States: {self.n_states}
Convergence: {'Yes' if self.converged_ else 'No'}
Iterations: {self.n_iter_}
Log-Likelihood: {self.log_likelihood_:.4f}
AIC: {self.aic_:.4f}
BIC: {self.bic_:.4f}

Emission Parameters (Gaussian):
"""
        for s in range(self.n_states):
            name = params['state_names'][s]
            mu = params['means'][s]
            sigma = np.sqrt(params['variances'][s])
            summary += f"  {name:8s}: mu={mu:>8.6f}, sigma={sigma:>8.6f}\n"

        summary += f"\nTransition Matrix:\n"
        summary += "       To: " + "  ".join([f"{n:>6s}" for n in params['state_names']]) + "\n"
        for i, name in enumerate(params['state_names']):
            row = params['transition_matrix'][i]
            summary += f"From {name:>6s}: " + "  ".join([f"{p:>6.3f}" for p in row]) + "\n"

        summary += f"\nInitial Probabilities:\n"
        for s in range(self.n_states):
            name = params['state_names'][s]
            prob = params['initial_probs'][s]
            summary += f"  {name:8s}: {prob:.4f}\n"

        summary += "="*60

        return summary


if __name__ == '__main__':
    # Test baseline HMM
    from data.downloader import MarketDataDownloader
    from data.feature_builder import FeatureBuilder
    from datetime import datetime, timedelta

    # Download data
    downloader = MarketDataDownloader()
    end_date = datetime.now().strftime('%Y-%m-%d')
    start_date = (datetime.now() - timedelta(days=1500)).strftime('%Y-%m-%d')

    logger.info(f"Downloading data from {start_date} to {end_date}")
    raw_data = downloader.download_all(start_date, end_date)

    # Build features
    builder = FeatureBuilder()
    returns, covariates, dates = builder.build_features(raw_data)

    # Fit baseline HMM
    baseline = ConstantTransitionHMM(n_states=3, random_state=42, max_iter=50)
    baseline.fit(returns, verbose=True)

    # Print summary
    print(baseline.summary())

    # Test prediction
    proba = baseline.predict_proba(returns[-100:])
    print(f"\nLast 5 regime probabilities:")
    print(proba[-5:])
