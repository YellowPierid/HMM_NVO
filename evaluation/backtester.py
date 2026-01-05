"""
Backtesting framework for TVTP-HMM models.

Implements:
- Rolling window walk-forward validation
- Train/test split management
- Model comparison infrastructure
- Out-of-sample performance tracking
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass
from datetime import datetime
import logging

from evaluation.metrics import compute_all_metrics

logger = logging.getLogger(__name__)


@dataclass
class BacktestConfig:
    """Configuration for backtesting."""
    train_window: int  # Number of observations for training
    test_window: int  # Number of observations for testing
    step_size: int  # Number of observations to roll forward
    min_train_size: int  # Minimum training size
    prediction_mode: str = 'smoother'  # 'filter', 'smoother', 'viterbi'
    risk_free_rate: float = 0.0  # Annualized risk-free rate
    labels: List[int] = None  # State labels

    def __post_init__(self):
        if self.labels is None:
            self.labels = [0, 1, 2]  # Default: Bull/Neutral/Bear


@dataclass
class BacktestFold:
    """Single fold in walk-forward validation."""
    fold_idx: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int
    train_dates: Optional[np.ndarray] = None
    test_dates: Optional[np.ndarray] = None


@dataclass
class BacktestResult:
    """Results for a single backtest fold."""
    fold: BacktestFold
    metrics: Dict[str, float]
    predictions: Dict[str, np.ndarray]  # 'y_pred', 'probs', 'trans_probs'
    fit_time: float  # Seconds to fit model
    predict_time: float  # Seconds to predict
    converged: bool  # Did EM converge?
    n_iterations: int  # EM iterations


class RollingWindowBacktester:
    """
    Rolling window walk-forward backtesting.

    Splits data into overlapping train/test windows and evaluates
    out-of-sample performance.
    """

    def __init__(self, config: BacktestConfig):
        """
        Initialize backtester.

        Args:
            config: Backtesting configuration
        """
        self.config = config

    def generate_folds(
        self,
        T: int,
        dates: Optional[np.ndarray] = None
    ) -> List[BacktestFold]:
        """
        Generate train/test folds for rolling window validation.

        Args:
            T: Total number of observations
            dates: Optional date array for tracking

        Returns:
            List of BacktestFold objects
        """
        folds = []
        fold_idx = 0

        # Start with first valid training window
        train_start = 0
        train_end = self.config.train_window

        while train_end + self.config.test_window <= T:
            test_start = train_end
            test_end = min(test_start + self.config.test_window, T)

            fold = BacktestFold(
                fold_idx=fold_idx,
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
                train_dates=dates[train_start:train_end] if dates is not None else None,
                test_dates=dates[test_start:test_end] if dates is not None else None
            )
            folds.append(fold)

            # Roll forward
            train_start += self.config.step_size
            train_end += self.config.step_size
            fold_idx += 1

            # Stop if training window becomes too small
            if train_end - train_start < self.config.min_train_size:
                break

        logger.info(f"[INFO] Generated {len(folds)} backtest folds")
        return folds

    def run_fold(
        self,
        model_factory: Callable,
        returns: np.ndarray,
        covariates: np.ndarray,
        fold: BacktestFold,
        y_true: Optional[np.ndarray] = None
    ) -> BacktestResult:
        """
        Run a single backtest fold.

        Args:
            model_factory: Function that creates a fresh model instance
            returns: Asset returns (T,)
            covariates: Covariate matrix (T, n_features)
            fold: Backtest fold specification
            y_true: True state labels (T,), if available for evaluation

        Returns:
            BacktestResult with metrics and predictions
        """
        import time

        # Extract train/test data
        returns_train = returns[fold.train_start:fold.train_end]
        covariates_train = covariates[fold.train_start:fold.train_end]

        returns_test = returns[fold.test_start:fold.test_end]
        covariates_test = covariates[fold.test_start:fold.test_end]

        # Create fresh model
        model = model_factory()

        # Fit model
        logger.info(f"[INFO] Fold {fold.fold_idx}: Training on {len(returns_train)} observations")
        fit_start = time.time()
        try:
            model.fit(returns_train, covariates_train)
            fit_time = time.time() - fit_start
            converged = True
            n_iterations = getattr(model, 'n_iter_', -1)
        except Exception as e:
            logger.error(f"[ERROR] Fold {fold.fold_idx}: Model fit failed: {e}")
            # Return empty result
            return BacktestResult(
                fold=fold,
                metrics={'error': str(e)},
                predictions={},
                fit_time=0.0,
                predict_time=0.0,
                converged=False,
                n_iterations=0
            )

        # Predict on test set
        predict_start = time.time()
        try:
            # Map prediction_mode to use_smoother parameter
            use_smoother = self.config.prediction_mode == 'smoother'
            probs = model.predict_proba(
                returns_test,
                covariates_test,
                use_smoother=use_smoother
            )
            y_pred = np.argmax(probs, axis=1)

            # Get transition probabilities if available
            trans_probs = None
            if hasattr(model, 'predict_transition_probs'):
                try:
                    trans_probs = model.predict_transition_probs(covariates_test)
                except:
                    pass

            predict_time = time.time() - predict_start
        except Exception as e:
            logger.error(f"[ERROR] Fold {fold.fold_idx}: Prediction failed: {e}")
            return BacktestResult(
                fold=fold,
                metrics={'error': str(e)},
                predictions={},
                fit_time=fit_time,
                predict_time=0.0,
                converged=converged,
                n_iterations=n_iterations
            )

        # Compute metrics (if ground truth available)
        if y_true is not None:
            y_true_test = y_true[fold.test_start:fold.test_end]
            metrics = compute_all_metrics(
                returns=returns_test,
                y_true=y_true_test,
                y_pred=y_pred,
                probs=probs,
                trans_probs=trans_probs,
                risk_free_rate=self.config.risk_free_rate,
                labels=self.config.labels
            )
        else:
            # No ground truth: only compute economic metrics
            from evaluation.metrics import HMMMetrics
            metrics = HMMMetrics.economic_metrics(
                returns_test,
                probs,
                self.config.risk_free_rate,
                self.config.labels
            )

        logger.info(f"[INFO] Fold {fold.fold_idx}: Test accuracy = {metrics.get('accuracy', np.nan):.3f}")

        return BacktestResult(
            fold=fold,
            metrics=metrics,
            predictions={
                'y_pred': y_pred,
                'probs': probs,
                'trans_probs': trans_probs
            },
            fit_time=fit_time,
            predict_time=predict_time,
            converged=converged,
            n_iterations=n_iterations
        )

    def run_backtest(
        self,
        model_factory: Callable,
        returns: np.ndarray,
        covariates: np.ndarray,
        dates: Optional[np.ndarray] = None,
        y_true: Optional[np.ndarray] = None
    ) -> List[BacktestResult]:
        """
        Run full walk-forward backtest.

        Args:
            model_factory: Function that creates a fresh model instance
            returns: Asset returns (T,)
            covariates: Covariate matrix (T, n_features)
            dates: Optional date array
            y_true: True state labels (T,), if available

        Returns:
            List of BacktestResult objects, one per fold
        """
        T = len(returns)
        folds = self.generate_folds(T, dates)

        results = []
        for fold in folds:
            logger.info(f"[INFO] Running fold {fold.fold_idx + 1}/{len(folds)}")
            result = self.run_fold(model_factory, returns, covariates, fold, y_true)
            results.append(result)

        return results

    def summarize_results(self, results: List[BacktestResult]) -> pd.DataFrame:
        """
        Summarize backtest results across all folds.

        Args:
            results: List of BacktestResult objects

        Returns:
            DataFrame with aggregated metrics
        """
        summary = []

        for result in results:
            row = {
                'fold': result.fold.fold_idx,
                'train_start': result.fold.train_start,
                'train_end': result.fold.train_end,
                'test_start': result.fold.test_start,
                'test_end': result.fold.test_end,
                'fit_time': result.fit_time,
                'predict_time': result.predict_time,
                'converged': result.converged,
                'n_iterations': result.n_iterations
            }
            row.update(result.metrics)
            summary.append(row)

        df = pd.DataFrame(summary)
        return df

    def aggregate_metrics(self, results: List[BacktestResult]) -> Dict[str, float]:
        """
        Aggregate metrics across all folds.

        Args:
            results: List of BacktestResult objects

        Returns:
            Dictionary with mean/std of each metric
        """
        df = self.summarize_results(results)

        # Exclude non-numeric columns
        exclude_cols = ['fold', 'train_start', 'train_end', 'test_start', 'test_end',
                        'converged', 'confusion_matrix']
        numeric_cols = [c for c in df.columns if c not in exclude_cols and df[c].dtype in [np.float64, np.int64]]

        aggregated = {}
        for col in numeric_cols:
            aggregated[f'{col}_mean'] = df[col].mean()
            aggregated[f'{col}_std'] = df[col].std()
            aggregated[f'{col}_min'] = df[col].min()
            aggregated[f'{col}_max'] = df[col].max()

        # Overall convergence rate
        aggregated['convergence_rate'] = df['converged'].mean()

        return aggregated


class ExpandingWindowBacktester(RollingWindowBacktester):
    """
    Expanding window backtesting.

    Training set grows over time, test set rolls forward.
    """

    def generate_folds(
        self,
        T: int,
        dates: Optional[np.ndarray] = None
    ) -> List[BacktestFold]:
        """
        Generate train/test folds for expanding window validation.

        Args:
            T: Total number of observations
            dates: Optional date array for tracking

        Returns:
            List of BacktestFold objects
        """
        folds = []
        fold_idx = 0

        # Start with first valid training window
        train_start = 0
        train_end = self.config.train_window

        while train_end + self.config.test_window <= T:
            test_start = train_end
            test_end = min(test_start + self.config.test_window, T)

            fold = BacktestFold(
                fold_idx=fold_idx,
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
                train_dates=dates[train_start:train_end] if dates is not None else None,
                test_dates=dates[test_start:test_end] if dates is not None else None
            )
            folds.append(fold)

            # Expand training window (train_start stays at 0)
            train_end += self.config.step_size
            fold_idx += 1

        logger.info(f"[INFO] Generated {len(folds)} expanding window folds")
        return folds


def compare_models(
    model_factories: Dict[str, Callable],
    returns: np.ndarray,
    covariates: np.ndarray,
    config: BacktestConfig,
    dates: Optional[np.ndarray] = None,
    y_true: Optional[np.ndarray] = None
) -> pd.DataFrame:
    """
    Compare multiple models using the same backtest configuration.

    Args:
        model_factories: Dictionary mapping model names to factory functions
        returns: Asset returns (T,)
        covariates: Covariate matrix (T, n_features)
        config: Backtesting configuration
        dates: Optional date array
        y_true: True state labels (T,), if available

    Returns:
        DataFrame comparing aggregated metrics across models
    """
    backtester = RollingWindowBacktester(config)

    comparison = []
    for model_name, factory in model_factories.items():
        logger.info(f"[INFO] Backtesting model: {model_name}")
        results = backtester.run_backtest(factory, returns, covariates, dates, y_true)
        metrics = backtester.aggregate_metrics(results)
        metrics['model'] = model_name
        comparison.append(metrics)

    df = pd.DataFrame(comparison)
    df = df.set_index('model')

    return df
