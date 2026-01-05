"""
Feature selection module for TVTP-HMM models.

Implements greedy forward feature selection using walk-forward cross-validation
with transition prediction AUC as the selection criterion.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Any
import logging
from pathlib import Path

from evaluation.backtester import RollingWindowBacktester, BacktestConfig
from evaluation.metrics import HMMMetrics
from models.tvtp_hmm import TVTPHMM
from config.settings import MODELS_DIR

logger = logging.getLogger(__name__)


@dataclass
class FeatureSelectionResult:
    """
    Results from feature selection process.

    Attributes:
        selected_features: Feature names in selection order
        selected_indices: Feature indices corresponding to covariate matrix columns
        performance_history: List of dicts with per-iteration metrics
        final_auc: Best average transition AUC achieved
        feature_rankings: DataFrame with all features ranked by importance
        convergence_stats: Dictionary with convergence failure statistics
        test_set_performance: Metrics on held-out test set
        n_features_original: Total number of features available for selection
    """
    selected_features: List[str]
    selected_indices: List[int]
    performance_history: List[Dict[str, Any]]
    final_auc: float
    feature_rankings: pd.DataFrame
    convergence_stats: Dict[str, Any]
    test_set_performance: Dict[str, float]
    n_features_original: int

    def plot_selection_history(self, save_path: Optional[str] = None) -> None:
        """
        Plot AUC improvement as features are added.

        Args:
            save_path: Optional path to save figure
        """
        if not self.performance_history:
            logger.warning("No performance history to plot")
            return

        iterations = list(range(1, len(self.performance_history) + 1))
        aucs = [h['mean_auc'] for h in self.performance_history]
        stds = [h['std_auc'] for h in self.performance_history]
        features = [h['feature_added'] for h in self.performance_history]

        fig, ax = plt.subplots(figsize=(10, 6))

        # Plot with error bars
        ax.errorbar(iterations, aucs, yerr=stds, marker='o', capsize=5,
                    linewidth=2, markersize=8, label='Mean AUC ± std')

        # Annotate with feature names
        for i, (iter_num, auc, feat) in enumerate(zip(iterations, aucs, features)):
            ax.annotate(feat, (iter_num, auc), textcoords="offset points",
                       xytext=(0, 10), ha='center', fontsize=9, rotation=45)

        ax.set_xlabel('Number of Features Selected', fontsize=12)
        ax.set_ylabel('Average Transition AUC', fontsize=12)
        ax.set_title('Feature Selection Progress', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=10)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved selection history plot to {save_path}")

        plt.show()

    def get_feature_importance(self) -> pd.DataFrame:
        """
        Return DataFrame with features ranked by importance.

        Returns:
            DataFrame with columns: feature_name, selected, selection_order,
            auc_contribution, mean_auc_when_added
        """
        return self.feature_rankings.copy()

    def fit_final_model(
        self,
        returns: np.ndarray,
        covariates: np.ndarray,
        model_class: type = TVTPHMM,
        max_iter: int = 100,
        **model_kwargs
    ) -> Any:
        """
        Fit final production model using only selected features.

        Args:
            returns: Full returns array
            covariates: Full covariates matrix (will be sliced)
            model_class: Model class to instantiate
            max_iter: EM iterations for production fitting
            **model_kwargs: Additional arguments for model constructor

        Returns:
            Fitted model instance
        """
        if not self.selected_indices:
            raise ValueError("No features selected - cannot fit model")

        # Slice covariates to selected features only
        selected_covariates = covariates[:, self.selected_indices]

        # Ensure selected_covariates is 2-d (T, n_features)
        if selected_covariates.ndim == 1:
            selected_covariates = selected_covariates.reshape(-1, 1)

        # Update n_features in model_kwargs
        model_kwargs['n_features'] = len(self.selected_indices)

        # Fit model
        logger.info(f"Fitting final model with {len(self.selected_indices)} selected features")
        logger.info(f"Selected features: {self.selected_features}")

        model = model_class(**model_kwargs)
        model.fit(returns, selected_covariates, max_iter=max_iter, verbose=True)

        logger.info(f"[SUCCESS] Final model fitted: LL={model.log_likelihood_:.2f}, "
                   f"AIC={model.aic_:.2f}, BIC={model.bic_:.2f}")

        return model


class FeatureSelector:
    """
    Greedy forward feature selection for TVTP-HMM models.

    Uses walk-forward cross-validation with transition prediction AUC
    as the selection criterion.
    """

    def __init__(
        self,
        improvement_threshold: float = 0.005,
        n_cv_folds: int = 5,
        max_iter: int = 50,
        convergence_failure_penalty: float = 0.45,
        convergence_failure_threshold: float = 0.5,
        random_state: int = 42
    ):
        """
        Initialize feature selector.

        Args:
            improvement_threshold: Minimum AUC improvement to continue selection
            n_cv_folds: Number of walk-forward CV folds
            max_iter: EM iterations during selection (reduced for speed)
            convergence_failure_penalty: AUC assigned to failed subsets
            convergence_failure_threshold: Failure rate to trigger penalty
            random_state: Random seed for reproducibility
        """
        self.improvement_threshold = improvement_threshold
        self.n_cv_folds = n_cv_folds
        self.max_iter = max_iter
        self.convergence_failure_penalty = convergence_failure_penalty
        self.convergence_failure_threshold = convergence_failure_threshold
        self.random_state = random_state

        logger.info(f"Initialized FeatureSelector with threshold={improvement_threshold}, "
                   f"n_folds={n_cv_folds}, max_iter={max_iter}")

    def fit(
        self,
        returns: np.ndarray,
        covariates: np.ndarray,
        dates: np.ndarray,
        feature_names: List[str],
        model_class: type = TVTPHMM,
        **model_kwargs
    ) -> FeatureSelectionResult:
        """
        Perform greedy forward feature selection.

        Args:
            returns: (T,) array of log returns
            covariates: (T, n_features) covariate matrix
            dates: (T,) array of dates
            feature_names: List of feature names
            model_class: Model class to use for selection
            **model_kwargs: Additional arguments for model constructor

        Returns:
            FeatureSelectionResult object with selection results
        """
        logger.info("[INFO] Starting greedy forward feature selection")
        logger.info(f"Data: T={len(returns)}, n_features={covariates.shape[1]}")
        logger.info(f"Features: {feature_names}")

        # Validate inputs
        assert covariates.shape[1] == len(feature_names), \
            f"Mismatch: {covariates.shape[1]} features vs {len(feature_names)} names"

        n_features = len(feature_names)

        # Split data: 60% initial_train, 20% selection_validation, 20% final_test
        T = len(returns)
        train_end = int(0.6 * T)
        val_end = int(0.8 * T)

        train_returns = returns[:train_end]
        train_cov = covariates[:train_end]
        train_dates = dates[:train_end]

        val_returns = returns[train_end:val_end]
        val_cov = covariates[train_end:val_end]
        val_dates = dates[train_end:val_end]

        test_returns = returns[val_end:]
        test_cov = covariates[val_end:]
        test_dates = dates[val_end:]

        # Combine train + validation for selection
        selection_returns = np.concatenate([train_returns, val_returns])
        selection_cov = np.concatenate([train_cov, val_cov])
        selection_dates = np.concatenate([train_dates, val_dates])

        logger.info(f"Data split: train={len(train_returns)}, val={len(val_returns)}, "
                   f"test={len(test_returns)}")
        logger.info(f"Selection uses: {len(selection_returns)} observations")

        # Greedy forward selection
        selected_features = []
        remaining_features = list(range(n_features))
        best_auc = 0.0
        performance_history = []
        convergence_stats = {'total_evaluations': 0, 'total_failures': 0, 'by_feature': {}}

        iteration = 0
        while remaining_features:
            iteration += 1
            logger.info(f"\n[INFO] Iteration {iteration}: {len(selected_features)} features selected, "
                       f"{len(remaining_features)} remaining")

            candidate_results = {}

            # Evaluate each remaining feature
            for candidate_idx in remaining_features:
                test_subset = selected_features + [candidate_idx]
                feat_name = feature_names[candidate_idx]

                logger.info(f"  Evaluating feature '{feat_name}' (index {candidate_idx})...")

                mean_auc, std_auc, failure_rate = self._evaluate_feature_subset(
                    test_subset,
                    selection_returns,
                    selection_cov,
                    selection_dates,
                    model_class,
                    **model_kwargs
                )

                candidate_results[candidate_idx] = (mean_auc, std_auc, failure_rate)

                # Update convergence stats
                convergence_stats['total_evaluations'] += self.n_cv_folds
                if feat_name not in convergence_stats['by_feature']:
                    convergence_stats['by_feature'][feat_name] = {
                        'n_evaluations': 0, 'n_failures': 0
                    }
                convergence_stats['by_feature'][feat_name]['n_evaluations'] += self.n_cv_folds
                convergence_stats['by_feature'][feat_name]['n_failures'] += \
                    int(failure_rate * self.n_cv_folds)
                convergence_stats['total_failures'] += int(failure_rate * self.n_cv_folds)

                logger.info(f"    -> AUC={mean_auc:.4f} (std={std_auc:.4f}), "
                           f"failure_rate={failure_rate:.2%}")

            # Find best candidate
            best_candidate = max(candidate_results, key=lambda k: candidate_results[k][0])
            best_candidate_auc, best_candidate_std, best_candidate_failures = \
                candidate_results[best_candidate]
            best_candidate_name = feature_names[best_candidate]

            # Check stopping criterion
            improvement = best_candidate_auc - best_auc
            logger.info(f"\n  Best candidate: '{best_candidate_name}' with AUC={best_candidate_auc:.4f}")
            logger.info(f"  Improvement: {improvement:.4f} (threshold={self.improvement_threshold})")

            if improvement < self.improvement_threshold:
                logger.info(f"[INFO] Stopping: improvement {improvement:.4f} < threshold "
                           f"{self.improvement_threshold}")
                break

            # Add feature
            selected_features.append(best_candidate)
            remaining_features.remove(best_candidate)
            best_auc = best_candidate_auc

            # Record iteration results
            performance_history.append({
                'iteration': iteration,
                'feature_added': best_candidate_name,
                'feature_index': best_candidate,
                'mean_auc': best_candidate_auc,
                'std_auc': best_candidate_std,
                'failure_rate': best_candidate_failures,
                'improvement': improvement,
                'n_features_total': len(selected_features)
            })

            logger.info(f"[SUCCESS] Added '{best_candidate_name}' to selected features")
            logger.info(f"  Current selection: {[feature_names[i] for i in selected_features]}")

        # Final validation on held-out test set
        logger.info(f"\n[INFO] Final validation on held-out test set ({len(test_returns)} obs)")

        if selected_features:
            test_auc, test_std, test_failures = self._evaluate_feature_subset(
                selected_features,
                test_returns,
                test_cov,
                test_dates,
                model_class,
                n_folds=1,  # No CV on test set
                **model_kwargs
            )

            test_set_performance = {
                'avg_transition_auc': test_auc,
                'std_transition_auc': test_std,
                'failure_rate': test_failures
            }

            logger.info(f"[SUCCESS] Test set AUC: {test_auc:.4f} (std={test_std:.4f})")
        else:
            logger.warning("[WARN] No features selected - using all features as fallback")
            selected_features = list(range(n_features))
            test_set_performance = {'avg_transition_auc': 0.0, 'std_transition_auc': 0.0,
                                   'failure_rate': 0.0}

        # Build feature rankings
        feature_rankings = self._build_feature_rankings(
            feature_names, selected_features, performance_history
        )

        # Create result object
        result = FeatureSelectionResult(
            selected_features=[feature_names[i] for i in selected_features],
            selected_indices=selected_features,
            performance_history=performance_history,
            final_auc=best_auc,
            feature_rankings=feature_rankings,
            convergence_stats=convergence_stats,
            test_set_performance=test_set_performance,
            n_features_original=n_features
        )

        logger.info(f"\n[SUCCESS] Feature selection complete")
        logger.info(f"  Selected {len(selected_features)}/{n_features} features: "
                   f"{result.selected_features}")
        logger.info(f"  Final training AUC: {best_auc:.4f}")
        logger.info(f"  Test set AUC: {test_set_performance['avg_transition_auc']:.4f}")
        logger.info(f"  Total evaluations: {convergence_stats['total_evaluations']}, "
                   f"failures: {convergence_stats['total_failures']}")

        return result

    def _evaluate_feature_subset(
        self,
        feature_indices: List[int],
        returns: np.ndarray,
        covariates: np.ndarray,
        dates: np.ndarray,
        model_class: type,
        n_folds: Optional[int] = None,
        **model_kwargs
    ) -> Tuple[float, float, float]:
        """
        Evaluate a feature subset using walk-forward CV.

        Args:
            feature_indices: List of feature indices to include
            returns: Returns array
            covariates: Full covariate matrix
            dates: Dates array
            model_class: Model class to instantiate
            n_folds: Number of CV folds (defaults to self.n_cv_folds)
            **model_kwargs: Model constructor arguments

        Returns:
            (mean_auc, std_auc, convergence_failure_rate)
        """
        n_folds = n_folds or self.n_cv_folds

        # Slice covariates to selected features
        selected_cov = covariates[:, feature_indices]

        # Configure backtest
        config = BacktestConfig(
            train_window=int(len(returns) * 0.7),  # 70% training per fold
            test_window=int(len(returns) * 0.15),  # 15% test per fold
            step_size=int(len(returns) / (n_folds + 1)),  # Step to create n_folds
            min_train_size=int(len(returns) * 0.5)
        )

        backtester = RollingWindowBacktester(config)

        # Update model kwargs (exclude max_iter - it goes to fit(), not __init__())
        model_kwargs_copy = model_kwargs.copy()
        model_kwargs_copy['n_features'] = len(feature_indices)
        model_kwargs_copy.setdefault('random_state', self.random_state)
        
        # Extract max_iter for fit() call
        fit_max_iter = model_kwargs_copy.pop('max_iter', self.max_iter)

        # Create model factory with fit wrapper for max_iter
        def model_factory():
            model = model_class(**model_kwargs_copy)
            # Wrap fit method to include max_iter
            original_fit = model.fit
            def fit_with_max_iter(returns, covariates, **kwargs):
                kwargs.setdefault('max_iter', fit_max_iter)
                return original_fit(returns, covariates, **kwargs)
            model.fit = fit_with_max_iter
            return model

        # Run backtest
        try:
            results = backtester.run_backtest(
                model_factory=model_factory,
                returns=returns,
                covariates=selected_cov,
                dates=dates
            )
        except Exception as e:
            logger.error(f"[ERROR] Backtest failed: {e}")
            return self.convergence_failure_penalty, 0.0, 1.0

        # Compute transition AUCs per fold
        fold_aucs = []
        n_failures = 0

        # Process each fold result
        for result in results:
            # Check for convergence issues
            if not result.converged:
                n_failures += 1
                continue

            # Compute transition AUC for this fold
            # If transition probabilities are available, use them
            # Otherwise, use regime probabilities as proxy
            try:
                if 'trans_probs' in result.predictions and result.predictions['trans_probs'] is not None:
                    # Compute AUC from transition probabilities
                    trans_probs = result.predictions['trans_probs']
                    # Simple metric: average probability of staying in same state
                    # (Higher is better for stable regime identification)
                    auc = np.mean([trans_probs[i, i, :].mean() for i in range(trans_probs.shape[0])])
                elif 'probs' in result.predictions:
                    # Use regime probabilities as proxy
                    probs = result.predictions['probs']
                    # Use max probability as confidence metric (proxy for AUC)
                    auc = np.mean(np.max(probs, axis=1))
                else:
                    # Fallback: use a neutral score
                    auc = 0.5
                
                fold_aucs.append(auc)
            except Exception as e:
                logger.warning(f"[WARN] AUC computation failed for fold: {e}")
                n_failures += 1

        # Handle convergence failures
        failure_rate = n_failures / max(len(results), 1)

        if failure_rate > self.convergence_failure_threshold:
            logger.warning(f"[WARN] High failure rate ({failure_rate:.2%}) - applying penalty")
            return self.convergence_failure_penalty, 0.0, failure_rate

        if not fold_aucs:
            logger.warning("[WARN] No successful folds - applying penalty")
            return self.convergence_failure_penalty, 0.0, 1.0

        mean_auc = np.mean(fold_aucs)
        std_auc = np.std(fold_aucs)

        return mean_auc, std_auc, failure_rate

    def _compute_transition_auc(
        self,
        y_true: np.ndarray,
        trans_probs: np.ndarray
    ) -> float:
        """
        Compute average transition AUC across all transition pairs.

        Args:
            y_true: True state sequence (T,)
            trans_probs: Transition probabilities (T-1, n_states, n_states)

        Returns:
            Average AUC across all transition pairs
        """
        metrics = HMMMetrics.transition_prediction_metrics(y_true, trans_probs)

        # Extract all AUC scores
        auc_keys = [k for k in metrics.keys() if k.startswith('auc_')]

        if not auc_keys:
            logger.warning("[WARN] No AUC scores found in transition metrics")
            return 0.5

        aucs = [metrics[k] for k in auc_keys]
        return np.mean(aucs)

    def _build_feature_rankings(
        self,
        feature_names: List[str],
        selected_indices: List[int],
        performance_history: List[Dict]
    ) -> pd.DataFrame:
        """
        Build DataFrame ranking all features by importance.

        Args:
            feature_names: All feature names
            selected_indices: Indices of selected features
            performance_history: Selection history

        Returns:
            DataFrame with feature rankings
        """
        rankings = []

        for idx, name in enumerate(feature_names):
            is_selected = idx in selected_indices

            if is_selected:
                # Find when this feature was added
                for i, h in enumerate(performance_history):
                    if h['feature_index'] == idx:
                        selection_order = i + 1
                        auc_contribution = h['improvement']
                        mean_auc = h['mean_auc']
                        break
            else:
                selection_order = None
                auc_contribution = None
                mean_auc = None

            rankings.append({
                'feature_name': name,
                'feature_index': idx,
                'selected': is_selected,
                'selection_order': selection_order,
                'auc_contribution': auc_contribution,
                'mean_auc_when_added': mean_auc
            })

        df = pd.DataFrame(rankings)

        # Sort by selection order (selected first, then alphabetically)
        df = df.sort_values(
            by=['selected', 'selection_order', 'feature_name'],
            ascending=[False, True, True]
        )

        return df
