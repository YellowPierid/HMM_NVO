"""
Integration test for Phase 1 components:
- Data downloader with retry and caching
- Feature engineering with 6 covariates
- Baseline HMM fitting and prediction
"""

import os
import tempfile
from datetime import datetime, timedelta

import numpy as np
import pytest

from config.settings import FEATURE_NAMES
from data.downloader import MarketDataDownloader
from data.feature_builder import FeatureBuilder
from models.classical_hmm import ConstantTransitionHMM


class TestPhase1Integration:
    """Integration tests for Phase 1 foundation components."""

    @pytest.fixture
    def temp_cache_db(self):
        """Create temporary cache database for testing."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = f.name
        yield db_path
        # Cleanup
        if os.path.exists(db_path):
            os.remove(db_path)

    @pytest.fixture
    def sample_date_range(self):
        """Get sample date range for testing (1 year of data)."""
        end_date = datetime.now()
        start_date = end_date - timedelta(days=500)  # ~2 years for features
        return start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d')

    def test_data_downloader_basic(self, temp_cache_db, sample_date_range):
        """Test basic data download functionality."""
        downloader = MarketDataDownloader(cache_db=temp_cache_db, max_retries=3)
        start_date, end_date = sample_date_range

        # Download single symbol
        nvo_data = downloader.download_symbol('NVO', start_date, end_date)

        # Assertions
        assert not nvo_data.empty, "Downloaded data should not be empty"
        assert 'Adj Close' in nvo_data.columns, "Should have Adj Close column"
        assert 'Volume' in nvo_data.columns, "Should have Volume column"
        assert nvo_data.index.name == 'Date', "Index should be Date"

        print(f"[SUCCESS] Downloaded NVO: {len(nvo_data)} rows")

    def test_data_downloader_caching(self, temp_cache_db, sample_date_range):
        """Test that caching works correctly."""
        downloader = MarketDataDownloader(cache_db=temp_cache_db, max_retries=3)
        start_date, end_date = sample_date_range

        # First download (should hit API)
        data1 = downloader.download_symbol('NVO', start_date, end_date)

        # Second download (should hit cache)
        data2 = downloader.download_symbol('NVO', start_date, end_date)

        # Should be identical
        assert len(data1) == len(data2), "Cached data should match original"
        assert (data1.index == data2.index).all(), "Dates should match"

        print(f"[SUCCESS] Cache validation passed")

    def test_data_downloader_all_symbols(self, temp_cache_db, sample_date_range):
        """Test downloading all required symbols."""
        downloader = MarketDataDownloader(cache_db=temp_cache_db, max_retries=3)
        start_date, end_date = sample_date_range

        # Download all symbols
        all_data = downloader.download_all(start_date, end_date)

        # Assertions
        expected_symbols = ['NVO', '^VIX', 'XLV', 'LLY', '^GSPC']
        for symbol in expected_symbols:
            assert symbol in all_data, f"Missing symbol: {symbol}"
            assert not all_data[symbol].empty, f"Empty data for {symbol}"

        print(f"[SUCCESS] Downloaded all {len(all_data)} symbols")

    def test_feature_builder_basic(self, temp_cache_db, sample_date_range):
        """Test feature engineering creates correct shapes."""
        # Download data
        downloader = MarketDataDownloader(cache_db=temp_cache_db, max_retries=3)
        start_date, end_date = sample_date_range
        raw_data = downloader.download_all(start_date, end_date)

        # Build features
        builder = FeatureBuilder(warmup_periods=60)
        returns, covariates, dates = builder.build_features(raw_data)

        # Assertions
        assert returns.shape[0] == covariates.shape[0] == dates.shape[0], \
            "Returns, covariates, dates should have same length"
        assert covariates.shape[1] == len(FEATURE_NAMES), \
            f"Should have {len(FEATURE_NAMES)} features"
        assert not np.isnan(returns).any(), "Returns should not contain NaN"
        assert not np.isnan(covariates).any(), "Covariates should not contain NaN"

        print(f"[SUCCESS] Built features: {returns.shape[0]} observations, {covariates.shape[1]} features")

    def test_feature_builder_warmup(self, temp_cache_db, sample_date_range):
        """Test that warmup period is correctly handled."""
        # Download data
        downloader = MarketDataDownloader(cache_db=temp_cache_db, max_retries=3)
        start_date, end_date = sample_date_range
        raw_data = downloader.download_all(start_date, end_date)

        # Original data length
        original_length = len(raw_data['NVO'])

        # Build features with warmup
        builder = FeatureBuilder(warmup_periods=60)
        returns, covariates, dates = builder.build_features(raw_data)

        # Should have dropped warmup period
        assert len(returns) < original_length, "Should have fewer observations after warmup"
        assert len(returns) <= original_length - 60, "Should drop at least warmup_periods observations"

        print(f"[SUCCESS] Warmup handling: {original_length} -> {len(returns)} observations")

    def test_feature_values_reasonable(self, temp_cache_db, sample_date_range):
        """Test that feature values are in reasonable ranges."""
        # Download data
        downloader = MarketDataDownloader(cache_db=temp_cache_db, max_retries=3)
        start_date, end_date = sample_date_range
        raw_data = downloader.download_all(start_date, end_date)

        # Build features
        builder = FeatureBuilder()
        returns, covariates, dates = builder.build_features(raw_data)

        # Check feature ranges (sanity checks)
        # VIX z-score should be roughly between -3 and 3
        vix_zscore = covariates[:, 0]
        assert np.abs(vix_zscore).max() < 10, "VIX z-score seems unreasonable"

        # Returns should be reasonable (not >50% daily)
        assert np.abs(returns).max() < 0.5, "Returns seem too large"

        # Volume ratio should be positive
        volume_ratio = covariates[:, 5]
        assert (volume_ratio > 0).all(), "Volume ratio should be positive"

        print(f"[SUCCESS] Feature value validation passed")

    def test_baseline_hmm_fit(self, temp_cache_db, sample_date_range):
        """Test baseline HMM fitting."""
        # Get data and features
        downloader = MarketDataDownloader(cache_db=temp_cache_db, max_retries=3)
        start_date, end_date = sample_date_range
        raw_data = downloader.download_all(start_date, end_date)

        builder = FeatureBuilder()
        returns, covariates, dates = builder.build_features(raw_data)

        # Fit baseline HMM
        baseline = ConstantTransitionHMM(n_states=3, random_state=42, n_iter=50)
        baseline.fit(returns, verbose=False)

        # Assertions
        assert baseline.is_fitted, "Model should be fitted"
        assert baseline.log_likelihood_ is not None, "Should have log-likelihood"
        assert baseline.aic_ is not None, "Should have AIC"
        assert baseline.bic_ is not None, "Should have BIC"

        print(f"[SUCCESS] Baseline HMM fitted: LL={baseline.log_likelihood_:.2f}, AIC={baseline.aic_:.2f}")

    def test_baseline_hmm_predict(self, temp_cache_db, sample_date_range):
        """Test baseline HMM prediction."""
        # Get data and features
        downloader = MarketDataDownloader(cache_db=temp_cache_db, max_retries=3)
        start_date, end_date = sample_date_range
        raw_data = downloader.download_all(start_date, end_date)

        builder = FeatureBuilder()
        returns, covariates, dates = builder.build_features(raw_data)

        # Fit and predict
        baseline = ConstantTransitionHMM(n_states=3, random_state=42, n_iter=50)
        baseline.fit(returns, verbose=False)

        # Test prediction
        proba = baseline.predict_proba(returns)
        states = baseline.predict(returns)

        # Assertions
        assert proba.shape == (len(returns), 3), "Probabilities should be (T, 3)"
        assert states.shape == (len(returns),), "States should be (T,)"
        assert np.allclose(proba.sum(axis=1), 1.0), "Probabilities should sum to 1"
        assert states.min() >= 0 and states.max() < 3, "States should be in [0, 1, 2]"

        print(f"[SUCCESS] Prediction validated: {len(states)} regime predictions")

    def test_baseline_hmm_parameters_reasonable(self, temp_cache_db, sample_date_range):
        """Test that fitted parameters are reasonable."""
        # Get data and features
        downloader = MarketDataDownloader(cache_db=temp_cache_db, max_retries=3)
        start_date, end_date = sample_date_range
        raw_data = downloader.download_all(start_date, end_date)

        builder = FeatureBuilder()
        returns, covariates, dates = builder.build_features(raw_data)

        # Fit model
        baseline = ConstantTransitionHMM(n_states=3, random_state=42, n_iter=50)
        baseline.fit(returns, verbose=False)

        # Get parameters
        params = baseline.get_parameters()

        # Check means are in reasonable range
        means = params['means']
        assert means.min() > -0.1, "Mean returns seem too negative"
        assert means.max() < 0.1, "Mean returns seem too positive"

        # Check variances are positive
        variances = params['variances']
        assert (variances > 0).all(), "Variances should be positive"

        # Check transition matrix is stochastic
        trans_mat = params['transition_matrix']
        assert np.allclose(trans_mat.sum(axis=1), 1.0), "Transition rows should sum to 1"
        assert (trans_mat >= 0).all(), "Transition probabilities should be non-negative"

        print(f"[SUCCESS] Parameter validation passed")
        print(f"  Means: {means}")
        print(f"  Stds:  {np.sqrt(variances)}")

    def test_end_to_end_phase1(self, temp_cache_db):
        """Full end-to-end test of Phase 1 pipeline."""
        print("\n" + "="*70)
        print("Phase 1 End-to-End Integration Test")
        print("="*70)

        # 1. Download data
        print("\n[1/3] Downloading market data...")
        downloader = MarketDataDownloader(cache_db=temp_cache_db, max_retries=3)
        end_date = datetime.now().strftime('%Y-%m-%d')
        start_date = (datetime.now() - timedelta(days=500)).strftime('%Y-%m-%d')
        raw_data = downloader.download_all(start_date, end_date)
        print(f"  Downloaded {len(raw_data)} symbols")

        # 2. Build features
        print("\n[2/3] Engineering features...")
        builder = FeatureBuilder()
        returns, covariates, dates = builder.build_features(raw_data)
        print(f"  Created {covariates.shape[1]} features for {len(returns)} observations")

        # 3. Fit baseline HMM
        print("\n[3/3] Fitting baseline HMM...")
        baseline = ConstantTransitionHMM(n_states=3, random_state=42, n_iter=50)
        baseline.fit(returns, verbose=False)
        print(f"  Model converged: {baseline.model.monitor_.converged}")
        print(f"  Log-likelihood: {baseline.log_likelihood_:.2f}")

        # Predict regimes
        states = baseline.predict(returns)
        regime_counts = np.bincount(states, minlength=3)
        print(f"\n  Regime distribution:")
        for i, name in enumerate(['Bull', 'Neutral', 'Bear']):
            pct = 100 * regime_counts[i] / len(states)
            print(f"    {name:8s}: {regime_counts[i]:4d} obs ({pct:5.1f}%)")

        print("\n" + "="*70)
        print("[SUCCESS] Phase 1 integration test completed!")
        print("="*70)


if __name__ == '__main__':
    # Run tests
    pytest.main([__file__, '-v', '-s'])
