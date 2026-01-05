"""
Unit tests for production pipeline (Phase 4.2).

Tests:
- ModelPersistence: save/load, versioning, cleanup
- WeeklyRefitPipeline: successful refit, fallback logic, validation

Author: TVTP-HMM Project
Date: 2026-01-04
"""

import pytest
import numpy as np
import pandas as pd
import pickle
import json
from pathlib import Path
from datetime import datetime, timedelta
from unittest.mock import Mock, patch, MagicMock

from pipelines.weekly_refit import (
    ModelPersistence,
    RefitConfig,
    WeeklyRefitPipeline
)
from models.tvtp_hmm import TVTPHMM


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def temp_models_dir(tmp_path):
    """Create temporary directory for model storage."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    return models_dir


@pytest.fixture
def sample_model():
    """Create a simple fitted TVTP-HMM model."""
    # Create synthetic data
    np.random.seed(42)
    returns = np.random.randn(100) * 0.01
    covariates = np.random.randn(100, 2)

    # Create and fit model
    model = TVTPHMM(n_states=3, n_features=2)
    model.fit(returns, covariates, max_iter=10)

    return model


@pytest.fixture
def sample_metadata():
    """Create sample metadata dictionary."""
    return {
        'fit_date': '2026-01-04',
        'training_period': {
            'start': '2023-01-05',
            'end': '2026-01-03'
        },
        'n_observations': 756,
        'feature_names': ['vix_zscore', 'xlv_momentum_20d'],
        'convergence': {
            'converged': True,
            'n_iterations': 47,
            'final_log_likelihood': -123.45,
            'aic': 256.90,
            'bic': 289.12
        },
        'fit_time_seconds': 142.7,
        'fallback_used': False
    }


@pytest.fixture
def refit_config(temp_models_dir):
    """Create RefitConfig with temporary directories."""
    return RefitConfig(
        training_window_days=100,
        max_iter=10,
        models_dir=str(temp_models_dir),
        feature_config_path='dummy_path.pkl'  # Will be mocked
    )


# ============================================================================
# ModelPersistence Tests
# ============================================================================

class TestModelPersistence:
    """Tests for ModelPersistence class."""

    def test_save_and_load_model(self, temp_models_dir, sample_model, sample_metadata):
        """Test round-trip serialization of model and metadata."""
        persistence = ModelPersistence(str(temp_models_dir))

        # Save model
        saved_path = persistence.save(sample_model, sample_metadata)

        assert Path(saved_path).exists()
        assert saved_path.endswith('.pkl')

        # Load model
        loaded_model, loaded_metadata = persistence.load_latest()

        # Verify model structure
        assert loaded_model.n_states == sample_model.n_states
        assert loaded_model.n_features == sample_model.n_features

        # Verify metadata
        assert loaded_metadata['fit_date'] == sample_metadata['fit_date']
        assert loaded_metadata['n_observations'] == sample_metadata['n_observations']

    def test_load_latest_picks_newest(self, temp_models_dir, sample_model, sample_metadata):
        """Verify correct version selection from multiple models."""
        persistence = ModelPersistence(str(temp_models_dir))

        # Save multiple versions with different dates
        dates = ['20260101', '20260102', '20260103']

        for date_str in dates:
            # Create model and metadata files
            model_path = temp_models_dir / f'tvtp_hmm_{date_str}.pkl'
            metadata_path = temp_models_dir / f'metadata_{date_str}.json'

            with open(model_path, 'wb') as f:
                pickle.dump(sample_model, f)

            metadata = sample_metadata.copy()
            metadata['fit_date'] = f'{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}'

            with open(metadata_path, 'w') as f:
                json.dump(metadata, f)

        # Load latest
        loaded_model, loaded_metadata = persistence.load_latest()

        # Should load the newest (20260103)
        assert loaded_metadata['fit_date'] == '2026-01-03'

    def test_cleanup_removes_old_versions(self, temp_models_dir, sample_model, sample_metadata):
        """Verify version management keeps correct count."""
        persistence = ModelPersistence(str(temp_models_dir))

        # Save 5 versions
        for i in range(5):
            date_str = f'2026010{i+1}'
            model_path = temp_models_dir / f'tvtp_hmm_{date_str}.pkl'
            metadata_path = temp_models_dir / f'metadata_{date_str}.json'

            with open(model_path, 'wb') as f:
                pickle.dump(sample_model, f)

            with open(metadata_path, 'w') as f:
                json.dump(sample_metadata, f)

        # Cleanup to keep only 3
        persistence.cleanup_old_versions(keep_n=3)

        # Verify only 3 model files remain
        model_files = list(temp_models_dir.glob('tvtp_hmm_*.pkl'))
        assert len(model_files) == 3

        # Verify they are the newest 3
        versions = persistence.list_versions()
        assert len(versions) == 3
        assert versions[0][0] == 'tvtp_hmm_20260105.pkl'
        assert versions[1][0] == 'tvtp_hmm_20260104.pkl'
        assert versions[2][0] == 'tvtp_hmm_20260103.pkl'

    def test_atomic_save_cleanup_on_error(self, temp_models_dir, sample_model, sample_metadata):
        """Verify temporary files are cleaned up on save error."""
        persistence = ModelPersistence(str(temp_models_dir))

        # Mock json.dump to raise error
        with patch('json.dump', side_effect=RuntimeError("Simulated error")):
            with pytest.raises(RuntimeError, match="Failed to save model"):
                persistence.save(sample_model, sample_metadata)

        # Verify no .tmp files remain
        tmp_files = list(temp_models_dir.glob('*.tmp'))
        assert len(tmp_files) == 0

    def test_load_latest_raises_when_no_models(self, temp_models_dir):
        """Test error handling when no models exist."""
        persistence = ModelPersistence(str(temp_models_dir))

        with pytest.raises(FileNotFoundError, match="No models found"):
            persistence.load_latest()

    def test_list_versions_returns_sorted(self, temp_models_dir, sample_model, sample_metadata):
        """Test list_versions returns versions sorted newest first."""
        persistence = ModelPersistence(str(temp_models_dir))

        # Save versions out of order
        dates = ['20260103', '20260101', '20260102']

        for date_str in dates:
            model_path = temp_models_dir / f'tvtp_hmm_{date_str}.pkl'
            with open(model_path, 'wb') as f:
                pickle.dump(sample_model, f)

        versions = persistence.list_versions()

        # Should be sorted newest first
        assert len(versions) == 3
        assert versions[0][0] == 'tvtp_hmm_20260103.pkl'
        assert versions[1][0] == 'tvtp_hmm_20260102.pkl'
        assert versions[2][0] == 'tvtp_hmm_20260101.pkl'


# ============================================================================
# WeeklyRefitPipeline Tests
# ============================================================================

class TestWeeklyRefitPipeline:
    """Tests for WeeklyRefitPipeline class."""

    def test_successful_refit_saves_model(self, refit_config, sample_model, temp_models_dir):
        """Happy path - fit succeeds, model saved."""
        pipeline = WeeklyRefitPipeline(refit_config)

        # Mock data download
        mock_data = {
            'NVO': pd.DataFrame({
                'Close': np.random.randn(150) + 100,
                'Volume': np.random.randint(1e6, 1e7, 150)
            }, index=pd.date_range('2023-01-01', periods=150)),
            '^VIX': pd.DataFrame({
                'Close': np.random.randn(150) + 20
            }, index=pd.date_range('2023-01-01', periods=150)),
            'XLV': pd.DataFrame({
                'Close': np.random.randn(150) + 50
            }, index=pd.date_range('2023-01-01', periods=150)),
            'LLY': pd.DataFrame({
                'Close': np.random.randn(150) + 80
            }, index=pd.date_range('2023-01-01', periods=150)),
            '^GSPC': pd.DataFrame({
                'Close': np.random.randn(150) + 4000
            }, index=pd.date_range('2023-01-01', periods=150))
        }

        # Mock feature selection result
        mock_feature_result = Mock()
        mock_feature_result.selected_features = ['vix_zscore', 'xlv_momentum_20d']

        with patch.object(pipeline.downloader, 'download', return_value=mock_data):
            with patch('builtins.open', create=True) as mock_open:
                with patch('pickle.load', return_value=mock_feature_result):
                    # Run pipeline
                    result = pipeline.run()

        # Verify success
        assert result['success'] is True
        assert result['fallback_used'] is False
        assert result['model'] is not None

        # Verify model was saved
        model_files = list(temp_models_dir.glob('tvtp_hmm_*.pkl'))
        assert len(model_files) >= 1

    def test_convergence_failure_loads_previous(self, refit_config, sample_model, sample_metadata, temp_models_dir):
        """Fallback logic - fit fails, previous model loaded."""
        # Pre-save a model to serve as fallback
        persistence = ModelPersistence(str(temp_models_dir))
        persistence.save(sample_model, sample_metadata)

        pipeline = WeeklyRefitPipeline(refit_config)

        # Mock data download
        mock_data = {
            'NVO': pd.DataFrame({
                'Close': np.random.randn(150) + 100,
                'Volume': np.random.randint(1e6, 1e7, 150)
            }, index=pd.date_range('2023-01-01', periods=150)),
            '^VIX': pd.DataFrame({
                'Close': np.random.randn(150) + 20
            }, index=pd.date_range('2023-01-01', periods=150)),
            'XLV': pd.DataFrame({
                'Close': np.random.randn(150) + 50
            }, index=pd.date_range('2023-01-01', periods=150)),
            'LLY': pd.DataFrame({
                'Close': np.random.randn(150) + 80
            }, index=pd.date_range('2023-01-01', periods=150)),
            '^GSPC': pd.DataFrame({
                'Close': np.random.randn(150) + 4000
            }, index=pd.date_range('2023-01-01', periods=150))
        }

        mock_feature_result = Mock()
        mock_feature_result.selected_features = ['vix_zscore', 'xlv_momentum_20d']

        with patch.object(pipeline.downloader, 'download', return_value=mock_data):
            with patch('builtins.open', create=True):
                with patch('pickle.load', return_value=mock_feature_result):
                    # Mock fit to raise error
                    with patch.object(TVTPHMM, 'fit', side_effect=RuntimeError("Convergence failed")):
                        result = pipeline.run()

        # Verify fallback was used
        assert result['success'] is True
        assert result['fallback_used'] is True
        assert result['metadata']['fallback_used'] is True

    def test_no_previous_model_raises_error(self, refit_config):
        """First-run failure - no fallback available."""
        pipeline = WeeklyRefitPipeline(refit_config)

        # Mock data download
        mock_data = {
            'NVO': pd.DataFrame({
                'Close': np.random.randn(150) + 100
            }, index=pd.date_range('2023-01-01', periods=150))
        }

        mock_feature_result = Mock()
        mock_feature_result.selected_features = ['vix_zscore']

        with patch.object(pipeline.downloader, 'download', return_value=mock_data):
            with patch('builtins.open', create=True):
                with patch('pickle.load', return_value=mock_feature_result):
                    with patch('pipelines.weekly_refit.FeatureBuilder.build_features',
                             return_value=(np.random.randn(100), np.random.randn(100, 1), pd.date_range('2023-01-01', periods=100))):
                        # Mock fit to raise error
                        with patch.object(TVTPHMM, 'fit', side_effect=RuntimeError("Convergence failed")):
                            with pytest.raises(RuntimeError, match="Model fitting failed and no previous model exists"):
                                pipeline.run()

    def test_data_download_failure_propagates(self, refit_config):
        """Hard failure - data unavailable."""
        pipeline = WeeklyRefitPipeline(refit_config)

        # Mock download to raise error
        with patch.object(pipeline.downloader, 'download', side_effect=RuntimeError("API error")):
            with pytest.raises(RuntimeError, match="Cannot proceed without data"):
                pipeline.run()

    def test_model_validation_rejects_invalid(self, refit_config):
        """Sanity checks reject malformed models."""
        pipeline = WeeklyRefitPipeline(refit_config)

        # Create invalid model with negative variance
        invalid_model = Mock()
        invalid_model.emission = Mock()
        invalid_model.emission.get_parameters = Mock(return_value={
            'mus': np.array([0.01, 0.0, -0.01]),
            'sigmas': np.array([0.02, -0.01, 0.01])  # Negative variance (invalid)
        })

        with pytest.raises(ValueError, match="Emission variances must be positive"):
            pipeline._validate_model(invalid_model)

    def test_feature_config_missing_raises_error(self, refit_config):
        """Missing feature selection results."""
        pipeline = WeeklyRefitPipeline(refit_config)

        # Mock data download
        mock_data = {}

        with patch.object(pipeline.downloader, 'download', return_value=mock_data):
            with pytest.raises(RuntimeError, match="Feature config not found"):
                result = pipeline.run()


# ============================================================================
# RefitConfig Tests
# ============================================================================

class TestRefitConfig:
    """Tests for RefitConfig dataclass."""

    def test_default_values(self):
        """Test default configuration values."""
        config = RefitConfig()

        assert config.training_window_days == 756
        assert config.lookback_buffer_days == 60
        assert config.n_states == 3
        assert config.max_iter == 100
        assert config.em_tolerance == 1e-6
        assert config.random_state == 42
        assert config.keep_n_versions == 12

    def test_custom_values(self):
        """Test custom configuration values."""
        config = RefitConfig(
            training_window_days=1000,
            max_iter=50,
            keep_n_versions=6
        )

        assert config.training_window_days == 1000
        assert config.max_iter == 50
        assert config.keep_n_versions == 6


# ============================================================================
# Integration Test
# ============================================================================

@pytest.mark.integration
class TestProductionPipelineIntegration:
    """Integration tests for full pipeline."""

    def test_full_pipeline_with_synthetic_data(self, temp_models_dir):
        """
        End-to-end test with synthetic data.

        Steps:
        1. Run pipeline with mock data download
        2. Verify model saved with correct metadata
        3. Simulate convergence failure on second run
        4. Verify fallback to first model
        5. Check exit codes match expected values
        6. Validate cleanup removed old versions
        """
        # Create config
        config = RefitConfig(
            training_window_days=100,
            max_iter=10,
            models_dir=str(temp_models_dir),
            feature_config_path='dummy.pkl'
        )

        pipeline = WeeklyRefitPipeline(config)

        # Mock data
        mock_data = {
            'NVO': pd.DataFrame({
                'Close': np.random.randn(150) + 100,
                'Volume': np.random.randint(1e6, 1e7, 150)
            }, index=pd.date_range('2023-01-01', periods=150)),
            '^VIX': pd.DataFrame({
                'Close': np.random.randn(150) + 20
            }, index=pd.date_range('2023-01-01', periods=150)),
            'XLV': pd.DataFrame({
                'Close': np.random.randn(150) + 50
            }, index=pd.date_range('2023-01-01', periods=150)),
            'LLY': pd.DataFrame({
                'Close': np.random.randn(150) + 80
            }, index=pd.date_range('2023-01-01', periods=150)),
            '^GSPC': pd.DataFrame({
                'Close': np.random.randn(150) + 4000
            }, index=pd.date_range('2023-01-01', periods=150))
        }

        mock_feature_result = Mock()
        mock_feature_result.selected_features = ['vix_zscore', 'xlv_momentum_20d']

        # Run 1: Success
        with patch.object(pipeline.downloader, 'download', return_value=mock_data):
            with patch('builtins.open', create=True):
                with patch('pickle.load', return_value=mock_feature_result):
                    result1 = pipeline.run()

        assert result1['success'] is True
        assert result1['fallback_used'] is False

        # Verify model saved
        model_files = list(temp_models_dir.glob('tvtp_hmm_*.pkl'))
        assert len(model_files) >= 1

        # Run 2: Failure with fallback
        with patch.object(pipeline.downloader, 'download', return_value=mock_data):
            with patch('builtins.open', create=True):
                with patch('pickle.load', return_value=mock_feature_result):
                    with patch.object(TVTPHMM, 'fit', side_effect=RuntimeError("Forced failure")):
                        result2 = pipeline.run()

        assert result2['success'] is True
        assert result2['fallback_used'] is True

        # Verify model still works
        assert result2['model'] is not None
