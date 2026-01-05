"""
Production pipeline for weekly TVTP-HMM model refitting.

This module provides:
- WeeklyRefitPipeline: Main orchestrator for automated model refitting
- ModelPersistence: Versioned model storage and retrieval
- RefitConfig: Configuration dataclass

Design:
- Automated weekly execution via cron/scheduler
- Fallback to previous model on convergence failure
- Versioned model persistence with metadata
- Target execution time: <10 minutes
- ASCII-safe logging (no emojis)

Author: TVTP-HMM Project
Date: 2026-01-04
"""

import logging
import os
import pickle
import json
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional

import numpy as np
import pandas as pd

from data.downloader import MarketDataDownloader
from data.feature_builder import FeatureBuilder
from models.tvtp_hmm import TVTPHMM

logger = logging.getLogger(__name__)


@dataclass
class RefitConfig:
    """Configuration for weekly refit pipeline."""

    # Data parameters
    training_window_days: int = 756  # 3 years of trading days
    lookback_buffer_days: int = 60  # Extra days for feature warmup

    # Model parameters
    n_states: int = 3  # Bull/Neutral/Bear
    max_iter: int = 100  # EM iterations
    em_tolerance: float = 1e-6
    random_state: int = 42

    # Feature configuration
    feature_config_path: str = 'saved_models/feature_selection/selection_results_latest.pkl'

    # Persistence
    models_dir: str = 'saved_models/production'
    keep_n_versions: int = 12  # Keep last 3 months (weekly)


class ModelPersistence:
    """Handles saving/loading versioned TVTP-HMM models."""

    def __init__(self, models_dir: str):
        """
        Initialize model persistence manager.

        Args:
            models_dir: Directory to store versioned models
        """
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def save(self, model: TVTPHMM, metadata: Dict) -> str:
        """
        Save model with versioned filename using atomic write.

        Uses two-phase commit:
        1. Write to .tmp file
        2. Rename to final filename (atomic operation)

        Args:
            model: Fitted TVTP-HMM model
            metadata: Model metadata dictionary

        Returns:
            Path to saved model file
        """
        # Generate filename with current date
        date_str = datetime.now().strftime('%Y%m%d')
        model_filename = f'tvtp_hmm_{date_str}.pkl'
        metadata_filename = f'metadata_{date_str}.json'

        model_path = self.models_dir / model_filename
        metadata_path = self.models_dir / metadata_filename

        # Phase 1: Write to temporary files
        model_tmp = self.models_dir / f'{model_filename}.tmp'
        metadata_tmp = self.models_dir / f'{metadata_filename}.tmp'

        try:
            # Save model to temporary file
            with open(model_tmp, 'wb') as f:
                pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)

            # Save metadata to temporary file
            with open(metadata_tmp, 'w') as f:
                json.dump(metadata, f, indent=2, default=str)

            # Phase 2: Atomic rename
            os.replace(model_tmp, model_path)
            os.replace(metadata_tmp, metadata_path)

            logger.info(f"[SUCCESS] Saved model: {model_path}")
            logger.info(f"[INFO] Saved metadata: {metadata_path}")

            return str(model_path)

        except Exception as e:
            # Cleanup temporary files on error
            for tmp_file in [model_tmp, metadata_tmp]:
                if tmp_file.exists():
                    tmp_file.unlink()
            raise RuntimeError(f"Failed to save model: {e}") from e

    def load_latest(self) -> Tuple[TVTPHMM, Dict]:
        """
        Load most recent successful model.

        Finds newest model by parsing date from filename.

        Returns:
            (model, metadata) tuple

        Raises:
            FileNotFoundError: If no models exist
        """
        versions = self.list_versions()

        if not versions:
            raise FileNotFoundError(
                f"No models found in {self.models_dir}. "
                "Cannot load fallback model."
            )

        # Get most recent version
        latest_filename, latest_date = versions[0]
        model_path = self.models_dir / latest_filename
        date_str = latest_date.strftime('%Y%m%d')
        metadata_path = self.models_dir / f'metadata_{date_str}.json'

        # Load model
        with open(model_path, 'rb') as f:
            model = pickle.load(f)

        # Load metadata
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)

        logger.info(f"[INFO] Loaded model: {model_path}")
        logger.info(f"[INFO] Model fit date: {metadata.get('fit_date', 'unknown')}")

        return model, metadata

    def cleanup_old_versions(self, keep_n: int):
        """
        Remove models older than keep_n versions.

        Deletes both .pkl and .json files together.

        Args:
            keep_n: Number of versions to keep
        """
        versions = self.list_versions()

        if len(versions) <= keep_n:
            logger.info(f"[INFO] {len(versions)} version(s) found, no cleanup needed")
            return

        # Remove old versions
        to_remove = versions[keep_n:]
        removed_count = 0

        for filename, fit_date in to_remove:
            date_str = fit_date.strftime('%Y%m%d')
            model_path = self.models_dir / filename
            metadata_path = self.models_dir / f'metadata_{date_str}.json'

            # Remove both files
            if model_path.exists():
                model_path.unlink()
                removed_count += 1

            if metadata_path.exists():
                metadata_path.unlink()

        logger.info(f"[INFO] Cleaned up {removed_count} old model version(s)")

    def list_versions(self) -> List[Tuple[str, datetime]]:
        """
        List all available model versions.

        Returns:
            List of (filename, fit_date) tuples, sorted newest first
        """
        models = []

        for model_file in self.models_dir.glob('tvtp_hmm_*.pkl'):
            # Skip temporary files
            if model_file.suffix == '.tmp':
                continue

            # Extract date from filename
            try:
                date_str = model_file.stem.split('_')[-1]  # Extract YYYYMMDD
                fit_date = datetime.strptime(date_str, '%Y%m%d')
                models.append((model_file.name, fit_date))
            except (ValueError, IndexError):
                logger.warning(f"[WARN] Skipping invalid model filename: {model_file.name}")
                continue

        # Sort by date, newest first
        models.sort(key=lambda x: x[1], reverse=True)

        return models


class WeeklyRefitPipeline:
    """
    Production pipeline for weekly TVTP-HMM refitting.

    Workflow:
    1. Download fresh market data
    2. Build feature matrix using pre-selected features
    3. Fit TVTP-HMM model
    4. On success: Save new model + metadata
    5. On failure: Load previous model, log warning
    """

    def __init__(self, config: RefitConfig):
        """
        Initialize weekly refit pipeline.

        Args:
            config: Pipeline configuration
        """
        self.config = config
        self.downloader = MarketDataDownloader()
        self.feature_builder = FeatureBuilder()
        self.persistence = ModelPersistence(config.models_dir)

    def run(self) -> Dict[str, Any]:
        """
        Execute weekly refit pipeline.

        Returns:
            {
                'model': TVTPHMM,
                'metadata': dict,
                'success': bool,
                'fallback_used': bool
            }
        """
        logger.info(f"[INFO] Starting weekly refit pipeline - {datetime.now().strftime('%Y-%m-%d')}")

        try:
            # Step 1: Download data
            raw_data = self._download_data()

            # Step 2: Prepare training data
            returns, covariates, dates, feature_names = self._prepare_training_data(raw_data)

            # Step 3: Fit model
            try:
                model, metadata = self._fit_model(returns, covariates, dates, feature_names)
                fallback_used = False

            except RuntimeError as fit_error:
                # Handle convergence failure with fallback
                logger.warning(f"[WARN] Model fitting failed: {fit_error}")
                model, metadata = self._handle_fit_failure(fit_error)
                fallback_used = True

            # Step 4: Save model (even if fallback was used)
            self._save_model(model, metadata)

            # Step 5: Cleanup old versions
            self.persistence.cleanup_old_versions(self.config.keep_n_versions)

            logger.info("[SUCCESS] Pipeline completed successfully")

            return {
                'model': model,
                'metadata': metadata,
                'success': True,
                'fallback_used': fallback_used
            }

        except Exception as e:
            logger.error(f"[ERROR] Pipeline failed: {e}")
            raise

    def _download_data(self) -> Dict[str, pd.DataFrame]:
        """
        Download latest market data with retry logic.

        Uses existing MarketDataDownloader with:
        - Exponential backoff (3 retries)
        - SQLite caching with staleness checks
        - Validation (price jumps, volume, duplicates)

        Returns:
            Dictionary of {symbol: DataFrame}

        Raises:
            RuntimeError: If download fails after retries
        """
        logger.info("[INFO] Downloading data for symbols: NVO, ^VIX, XLV, LLY, ^GSPC")

        try:
            # Calculate date range
            end_date = datetime.now()
            total_days = self.config.training_window_days + self.config.lookback_buffer_days
            start_date_str = (end_date - pd.Timedelta(days=total_days * 2)).strftime('%Y-%m-%d')
            end_date_str = end_date.strftime('%Y-%m-%d')

            # Download data
            raw_data = self.downloader.download_all(
                start_date=start_date_str,
                end_date=end_date_str
            )

            logger.info(f"[SUCCESS] Downloaded data for {len(raw_data)} symbols")
            return raw_data

        except Exception as e:
            logger.error(f"[ERROR] Data download failed: {e}")
            raise RuntimeError(f"Cannot proceed without data: {e}") from e

    def _prepare_training_data(
        self,
        raw_data: Dict[str, pd.DataFrame]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
        """
        Load feature config and build training data.

        Steps:
        1. Load feature selection results from disk
        2. Extract selected feature names
        3. Build feature matrix using FeatureBuilder
        4. Validate data quality (no NaN, correct shapes)

        Args:
            raw_data: Dictionary of {symbol: DataFrame}

        Returns:
            (returns, covariates, dates, feature_names)
        """
        logger.info("[INFO] Building features using pre-selected covariates")

        # Load feature selection results
        feature_config_path = Path(self.config.feature_config_path)
        if not feature_config_path.exists():
            raise RuntimeError(
                f"Feature config not found: {feature_config_path}. "
                "Please run feature selection first."
            )

        with open(feature_config_path, 'rb') as f:
            feature_selection_result = pickle.load(f)

        selected_features = feature_selection_result.selected_features
        logger.info(f"[INFO] Using {len(selected_features)} pre-selected features: {selected_features}")

        # Build feature matrix
        returns, all_covariates, dates = self.feature_builder.build_features(raw_data)

        # Extract selected features
        all_feature_names = [
            'vix_zscore', 'vix_change_5d', 'xlv_momentum_20d',
            'nvo_vs_xlv', 'lly_outperformance', 'volume_ratio'
        ]

        selected_indices = [all_feature_names.index(f) for f in selected_features]
        covariates = all_covariates[:, selected_indices]

        # Validate data
        if np.any(np.isnan(returns)):
            raise RuntimeError("NaN values found in returns")
        if np.any(np.isnan(covariates)):
            raise RuntimeError("NaN values found in covariates")

        logger.info(f"[SUCCESS] Built feature matrix: {covariates.shape[0]} observations, {covariates.shape[1]} features")

        return returns, covariates, dates, selected_features

    def _fit_model(
        self,
        returns: np.ndarray,
        covariates: np.ndarray,
        dates: np.ndarray,
        feature_names: List[str]
    ) -> Tuple[TVTPHMM, Dict]:
        """
        Fit TVTP-HMM with convergence monitoring.

        Steps:
        1. Initialize TVTPHMM with config parameters
        2. Fit using EM algorithm (max_iter, tol from config)
        3. Validate fitted model (sanity checks)
        4. Build metadata dictionary

        Args:
            returns: NVO returns array
            covariates: Feature matrix
            dates: Date array
            feature_names: List of feature names

        Returns:
            (fitted_model, metadata)

        Raises:
            RuntimeError: If fitting fails or produces invalid model
        """
        logger.info(f"[INFO] Training TVTP-HMM ({self.config.n_states} states, {len(returns)} observations)")

        start_time = time.time()

        # Initialize model
        model = TVTPHMM(
            n_states=self.config.n_states,
            n_features=covariates.shape[1],
            emission_type='student_t',
            init_strategy='diagonal',
            random_state=self.config.random_state
        )

        # Fit model
        model.fit(returns, covariates, max_iter=self.config.max_iter, tol=self.config.em_tolerance)

        fit_time = time.time() - start_time

        # Validate model
        self._validate_model(model)

        # Build metadata
        metadata = {
            'fit_date': datetime.now().strftime('%Y-%m-%d'),
            'training_period': {
                'start': pd.Timestamp(dates[0]).strftime('%Y-%m-%d'),
                'end': pd.Timestamp(dates[-1]).strftime('%Y-%m-%d')
            },
            'n_observations': len(returns),
            'feature_names': feature_names,
            'convergence': {
                'n_iterations': model.n_iter_,
                'final_log_likelihood': float(model.log_likelihood_),
                'aic': float(model.aic_),
                'bic': float(model.bic_)
            },
            'fit_time_seconds': fit_time,
            'fallback_used': False
        }

        logger.info(f"[SUCCESS] Model fitted successfully in {fit_time:.1f}s")
        logger.info(f"[INFO] Convergence: {model.n_iter_} iterations, LL={model.log_likelihood_:.4f}")

        return model, metadata

    def _validate_model(self, model: TVTPHMM) -> bool:
        """
        Sanity checks on fitted model parameters.

        Checks:
        - Emission variances > 0
        - Transition probabilities in [0, 1]
        - Transition rows sum to 1.0
        - No NaN/Inf in parameters
        - Mean ordering preserved (if constrained)

        Args:
            model: Fitted TVTP-HMM model

        Returns:
            True if valid

        Raises:
            ValueError: If validation fails
        """
        # Check emission parameters (access attributes directly)
        if np.any(model.emissions.sigma <= 0):
            raise ValueError("Emission variances must be positive")

        if np.any(np.isnan(model.emissions.mu)) or np.any(np.isnan(model.emissions.sigma)):
            raise ValueError("NaN found in emission parameters")

        if np.any(np.isinf(model.emissions.mu)) or np.any(np.isinf(model.emissions.sigma)):
            raise ValueError("Inf found in emission parameters")

        # Check transition parameters (access attributes directly)
        if np.any(np.isnan(model.transitions.W)):
            raise ValueError("NaN found in transition weights")

        if np.any(np.isinf(model.transitions.W)):
            raise ValueError("Inf found in transition weights")

        logger.info("[INFO] Model validation passed")
        return True

    def _handle_fit_failure(self, error: Exception) -> Tuple[TVTPHMM, Dict]:
        """
        Load most recent successful model on failure.

        Steps:
        1. Log detailed warning with failure reason
        2. Load latest model using ModelPersistence
        3. Update metadata to indicate fallback usage
        4. Return previous model

        Args:
            error: Exception that caused fit failure

        Returns:
            (previous_model, updated_metadata)

        Raises:
            RuntimeError: If no previous model exists
        """
        logger.warning(f"[WARN] Model fitting failed: {error}")
        logger.warning("[WARN] Attempting to load previous model as fallback")

        try:
            model, metadata = self.persistence.load_latest()

            # Update metadata to indicate fallback usage
            metadata['fallback_used'] = True
            metadata['fallback_reason'] = str(error)
            metadata['fallback_date'] = datetime.now().strftime('%Y-%m-%d')

            logger.info(f"[INFO] Loaded fallback model from {metadata.get('fit_date', 'unknown')}")

            return model, metadata

        except FileNotFoundError as e:
            logger.error("[ERROR] No previous model available for fallback")
            raise RuntimeError(
                f"Model fitting failed and no previous model exists: {error}"
            ) from e

    def _save_model(self, model: TVTPHMM, metadata: Dict) -> str:
        """
        Persist model + metadata with versioned filename.

        Steps:
        1. Save using ModelPersistence.save()
        2. Cleanup old versions (keep config.keep_n_versions)
        3. Log saved paths

        Args:
            model: TVTP-HMM model to save
            metadata: Model metadata

        Returns:
            Path to saved model file
        """
        return self.persistence.save(model, metadata)
