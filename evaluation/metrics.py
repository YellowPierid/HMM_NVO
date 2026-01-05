"""
Evaluation metrics for TVTP-HMM models.

Implements:
- Classification metrics (accuracy, precision, recall, F1)
- Probabilistic metrics (log-loss, Brier score, AUC-ROC)
- Transition prediction metrics
- Economic metrics (Sharpe ratio, max drawdown)
"""

import numpy as np
from typing import Optional, Dict, Tuple
from scipy.special import xlogy
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    log_loss as sklearn_log_loss,
    roc_auc_score,
    confusion_matrix
)


class HMMMetrics:
    """
    Comprehensive evaluation metrics for HMM regime classification.

    Supports both hard labels (Viterbi) and soft probabilities (filter/smoother).
    """

    @staticmethod
    def classification_metrics(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        labels: Optional[list] = None
    ) -> Dict[str, float]:
        """
        Compute standard classification metrics.

        Args:
            y_true: True state labels (T,)
            y_pred: Predicted state labels (T,)
            labels: State labels (default: [0, 1, 2] for Bull/Neutral/Bear)

        Returns:
            Dictionary with accuracy, precision, recall, F1 (macro & weighted)
        """
        if labels is None:
            labels = [0, 1, 2]

        # Overall accuracy
        acc = accuracy_score(y_true, y_pred)

        # Precision, recall, F1 (macro and weighted)
        prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average='macro', zero_division=0
        )
        prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average='weighted', zero_division=0
        )

        # Per-class metrics
        prec_per_class, rec_per_class, f1_per_class, support = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average=None, zero_division=0
        )

        metrics = {
            'accuracy': acc,
            'precision_macro': prec_macro,
            'recall_macro': rec_macro,
            'f1_macro': f1_macro,
            'precision_weighted': prec_weighted,
            'recall_weighted': rec_weighted,
            'f1_weighted': f1_weighted,
        }

        # Add per-class metrics
        for i, label in enumerate(labels):
            metrics[f'precision_class_{label}'] = prec_per_class[i]
            metrics[f'recall_class_{label}'] = rec_per_class[i]
            metrics[f'f1_class_{label}'] = f1_per_class[i]
            metrics[f'support_class_{label}'] = int(support[i])

        return metrics

    @staticmethod
    def confusion_matrix_metrics(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        labels: Optional[list] = None
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        Compute confusion matrix and derived metrics.

        Args:
            y_true: True state labels (T,)
            y_pred: Predicted state labels (T,)
            labels: State labels

        Returns:
            Tuple of (confusion_matrix, metrics_dict)
        """
        if labels is None:
            labels = [0, 1, 2]

        cm = confusion_matrix(y_true, y_pred, labels=labels)

        # Normalized confusion matrix
        cm_norm = cm.astype('float') / cm.sum(axis=1, keepdims=True)
        cm_norm = np.nan_to_num(cm_norm)  # Handle division by zero

        # Compute diagonal dominance (higher = better)
        diag_dominance = np.trace(cm_norm) / len(labels)

        metrics = {
            'diagonal_dominance': diag_dominance,
            'total_samples': int(cm.sum())
        }

        return cm, metrics

    @staticmethod
    def probabilistic_metrics(
        y_true: np.ndarray,
        probs: np.ndarray,
        labels: Optional[list] = None
    ) -> Dict[str, float]:
        """
        Compute probabilistic metrics for soft predictions.

        Args:
            y_true: True state labels (T,)
            probs: Predicted probabilities (T, n_states)
            labels: State labels

        Returns:
            Dictionary with log-loss, Brier score, entropy
        """
        if labels is None:
            labels = [0, 1, 2]

        n_states = len(labels)
        T = len(y_true)

        # Log-loss (cross-entropy)
        log_loss_val = sklearn_log_loss(y_true, probs, labels=labels)

        # Brier score (mean squared error on probabilities)
        # Convert y_true to one-hot encoding
        y_true_onehot = np.zeros((T, n_states))
        for i, label in enumerate(labels):
            y_true_onehot[y_true == label, i] = 1.0

        brier_score = np.mean((probs - y_true_onehot) ** 2)

        # Average prediction entropy (higher = more uncertain)
        entropy = -np.mean(xlogy(probs, probs).sum(axis=1))

        # Calibration: expected vs observed frequencies
        # For each state, compare mean predicted prob to observed frequency
        calibration_error = 0.0
        for i, label in enumerate(labels):
            expected_freq = probs[:, i].mean()
            observed_freq = (y_true == label).mean()
            calibration_error += abs(expected_freq - observed_freq)
        calibration_error /= n_states

        metrics = {
            'log_loss': log_loss_val,
            'brier_score': brier_score,
            'avg_entropy': entropy,
            'calibration_error': calibration_error
        }

        return metrics

    @staticmethod
    def transition_prediction_metrics(
        y_true: np.ndarray,
        trans_probs: np.ndarray,
        labels: Optional[list] = None
    ) -> Dict[str, float]:
        """
        Evaluate transition probability predictions.

        Args:
            y_true: True state sequence (T,)
            trans_probs: Predicted transition probabilities (T-1, n_states, n_states)
                        trans_probs[t, i, j] = P(S_{t+1}=j | S_t=i, Z_t)
            labels: State labels

        Returns:
            Dictionary with transition-specific metrics
        """
        if labels is None:
            labels = [0, 1, 2]

        n_states = len(labels)
        T = len(y_true)

        # Build transition pairs
        trans_count = np.zeros((n_states, n_states))
        trans_log_prob_sum = 0.0

        for t in range(T - 1):
            i = y_true[t]  # Current state
            j = y_true[t + 1]  # Next state

            # Check if states are valid
            if i not in labels or j not in labels:
                continue

            i_idx = labels.index(i)
            j_idx = labels.index(j)

            trans_count[i_idx, j_idx] += 1

            # Log probability of observed transition
            prob_ij = trans_probs[t, i_idx, j_idx]
            trans_log_prob_sum += np.log(prob_ij + 1e-10)  # Avoid log(0)

        # Average log-likelihood of transitions
        n_transitions = trans_count.sum()
        avg_trans_log_prob = trans_log_prob_sum / max(n_transitions, 1)

        # Perplexity of transition predictions
        perplexity = np.exp(-avg_trans_log_prob)

        # AUC-ROC for transition prediction (if enough data)
        # For each transition type (i->j), treat as binary classification
        auc_scores = {}
        for i in range(n_states):
            for j in range(n_states):
                # Find timesteps where current state is i
                mask = (y_true[:-1] == labels[i])
                if mask.sum() < 2:
                    continue  # Need at least 2 samples

                # Ground truth: did transition to j occur?
                y_trans = (y_true[1:][mask] == labels[j]).astype(int)

                # Predicted probability of transition to j
                probs_j = trans_probs[mask, i, j]

                # Check if both classes exist
                if len(np.unique(y_trans)) < 2:
                    continue

                try:
                    auc = roc_auc_score(y_trans, probs_j)
                    auc_scores[f'auc_{labels[i]}to{labels[j]}'] = auc
                except ValueError:
                    pass  # Not enough data

        metrics = {
            'avg_trans_log_prob': avg_trans_log_prob,
            'trans_perplexity': perplexity,
            'n_transitions': int(n_transitions)
        }
        metrics.update(auc_scores)

        return metrics

    @staticmethod
    def economic_metrics(
        returns: np.ndarray,
        state_probs: np.ndarray,
        risk_free_rate: float = 0.0,
        labels: Optional[list] = None
    ) -> Dict[str, float]:
        """
        Compute economic metrics for regime-based strategies.

        Args:
            returns: Asset returns (T,)
            state_probs: State probabilities (T, n_states)
            risk_free_rate: Annualized risk-free rate (default: 0.0)
            labels: State labels (default: [0, 1, 2] for Bull/Neutral/Bear)

        Returns:
            Dictionary with Sharpe ratio, max drawdown, regime-conditional returns
        """
        if labels is None:
            labels = [0, 1, 2]

        n_states = len(labels)
        T = len(returns)

        # Assign each timestep to most likely state
        states = np.argmax(state_probs, axis=1)

        # Regime-conditional returns
        regime_returns = {}
        for i, label in enumerate(labels):
            mask = (states == i)
            if mask.sum() > 0:
                regime_ret = returns[mask]
                regime_returns[f'mean_return_state_{label}'] = regime_ret.mean()
                regime_returns[f'std_return_state_{label}'] = regime_ret.std()
                regime_returns[f'sharpe_state_{label}'] = (
                    (regime_ret.mean() - risk_free_rate / 252) /
                    (regime_ret.std() + 1e-10)
                )
            else:
                regime_returns[f'mean_return_state_{label}'] = np.nan
                regime_returns[f'std_return_state_{label}'] = np.nan
                regime_returns[f'sharpe_state_{label}'] = np.nan

        # Overall Sharpe ratio
        mean_ret = returns.mean()
        std_ret = returns.std()
        sharpe = (mean_ret - risk_free_rate / 252) / (std_ret + 1e-10)

        # Maximum drawdown
        cumulative = (1 + returns).cumprod()
        running_max = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min()

        # Calmar ratio (return / max drawdown)
        calmar = mean_ret * 252 / (abs(max_drawdown) + 1e-10)

        metrics = {
            'sharpe_ratio': sharpe,
            'annualized_return': mean_ret * 252,
            'annualized_volatility': std_ret * np.sqrt(252),
            'max_drawdown': max_drawdown,
            'calmar_ratio': calmar
        }
        metrics.update(regime_returns)

        return metrics


def compute_all_metrics(
    returns: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    trans_probs: Optional[np.ndarray] = None,
    risk_free_rate: float = 0.0,
    labels: Optional[list] = None
) -> Dict[str, float]:
    """
    Compute all evaluation metrics in one call.

    Args:
        returns: Asset returns (T,)
        y_true: True state labels (T,)
        y_pred: Predicted state labels (T,)
        probs: State probabilities (T, n_states)
        trans_probs: Transition probabilities (T-1, n_states, n_states), optional
        risk_free_rate: Annualized risk-free rate
        labels: State labels

    Returns:
        Dictionary with all metrics
    """
    metrics = HMMMetrics()

    all_metrics = {}

    # Classification metrics
    all_metrics.update(metrics.classification_metrics(y_true, y_pred, labels))

    # Confusion matrix
    cm, cm_metrics = metrics.confusion_matrix_metrics(y_true, y_pred, labels)
    all_metrics.update(cm_metrics)
    all_metrics['confusion_matrix'] = cm.tolist()

    # Probabilistic metrics
    all_metrics.update(metrics.probabilistic_metrics(y_true, probs, labels))

    # Transition prediction metrics (if available)
    if trans_probs is not None:
        all_metrics.update(metrics.transition_prediction_metrics(y_true, trans_probs, labels))

    # Economic metrics
    all_metrics.update(metrics.economic_metrics(returns, probs, risk_free_rate, labels))

    return all_metrics
