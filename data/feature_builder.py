"""
Feature engineering for TVTP-HMM regime prediction.
Builds 6 covariates from raw market data with proper alignment and warmup handling.
"""

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from config.settings import FEATURE_NAMES, ROLLING_WINDOW_MAX, logger


class FeatureBuilder:
    """
    Build time-varying covariates for TVTP-HMM transition probabilities.

    Features engineered:
    1. vix_zscore: VIX z-score (252-day rolling)
    2. vix_change_5d: 5-day VIX % change
    3. xlv_momentum_20d: XLV 20-day momentum
    4. nvo_vs_xlv: NVO relative strength vs XLV
    5. lly_outperformance: LLY outperformance vs NVO
    6. volume_ratio: NVO volume ratio vs 20-day MA
    """

    def __init__(self, warmup_periods: int = ROLLING_WINDOW_MAX):
        """
        Initialize feature builder.

        Args:
            warmup_periods: Number of observations to drop for rolling window warmup
        """
        self.warmup_periods = warmup_periods
        self.feature_names = FEATURE_NAMES

    def build_features(
        self,
        raw_data: Dict[str, pd.DataFrame]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Build aligned feature matrix from raw data.

        Process:
        1. Align all data on NVO trading days (forward-fill missing values)
        2. Compute 6 covariates using rolling windows
        3. Drop first WARMUP_PERIODS observations (clean approach)
        4. Return (returns, covariates, dates) as numpy arrays

        Args:
            raw_data: Dict mapping symbol to DataFrame (from downloader)
                     Expected keys: 'NVO', '^VIX', 'XLV', 'LLY', '^GSPC'

        Returns:
            Tuple of:
            - returns: (T,) array of NVO log returns
            - covariates: (T, 6) array of features
            - dates: (T,) array of datetime64 dates
        """
        logger.info("Building features from raw data...")

        # Extract price series and align on NVO trading days
        nvo = raw_data['NVO']['Adj Close']
        vix = raw_data['^VIX']['Adj Close'].reindex(nvo.index).ffill()
        xlv = raw_data['XLV']['Adj Close'].reindex(nvo.index).ffill()
        lly = raw_data['LLY']['Adj Close'].reindex(nvo.index).ffill()
        sp500 = raw_data['^GSPC']['Adj Close'].reindex(nvo.index).ffill()
        volume = raw_data['NVO']['Volume']

        logger.info(f"Aligned data: {len(nvo)} trading days")

        # Initialize feature DataFrame
        features = pd.DataFrame(index=nvo.index)

        # 1. VIX z-score (market risk)
        vix_mean_252 = vix.rolling(252).mean()
        vix_std_252 = vix.rolling(252).std()
        features['vix_zscore'] = (vix - vix_mean_252) / vix_std_252

        logger.info("Computed vix_zscore")

        # 2. VIX 5-day change (regime shift signal)
        features['vix_change_5d'] = vix.pct_change(5)

        logger.info("Computed vix_change_5d")

        # 3. XLV 20-day momentum (sector rotation)
        features['xlv_momentum_20d'] = xlv.pct_change(20)

        logger.info("Computed xlv_momentum_20d")

        # 4. NVO relative strength vs XLV (sector positioning)
        nvo_ret_20d = nvo.pct_change(20)
        xlv_ret_20d = xlv.pct_change(20)
        features['nvo_vs_xlv'] = nvo_ret_20d - xlv_ret_20d

        logger.info("Computed nvo_vs_xlv")

        # 5. LLY outperformance (competitive dynamics)
        lly_ret_20d = lly.pct_change(20)
        features['lly_outperformance'] = lly_ret_20d - nvo_ret_20d

        logger.info("Computed lly_outperformance")

        # 6. Volume ratio (institutional activity)
        volume_ma_20 = volume.rolling(20).mean()
        features['volume_ratio'] = volume / volume_ma_20

        logger.info("Computed volume_ratio")

        # Drop warmup period (first 60 observations for longest rolling window)
        # This is the clean approach - no expanding window bias
        features_clean = features.iloc[self.warmup_periods:].copy()

        logger.info(
            f"Dropped first {self.warmup_periods} rows for warmup, "
            f"{len(features_clean)} rows remaining"
        )

        # Drop any remaining NaN values (edge cases)
        features_clean = features_clean.dropna()

        logger.info(f"After dropna: {len(features_clean)} rows")

        # Compute returns aligned with features
        returns_series = np.log(nvo / nvo.shift(1)).loc[features_clean.index]

        # Convert to numpy arrays
        returns = returns_series.values
        covariates = features_clean.values
        dates = features_clean.index.values

        logger.info(
            f"[SUCCESS] Built features: returns shape={returns.shape}, "
            f"covariates shape={covariates.shape}"
        )

        # Validation checks
        assert returns.shape[0] == covariates.shape[0] == dates.shape[0], \
            "Mismatched lengths in returns/covariates/dates"
        assert covariates.shape[1] == len(FEATURE_NAMES), \
            f"Expected {len(FEATURE_NAMES)} features, got {covariates.shape[1]}"
        assert not np.isnan(returns).any(), "NaN found in returns"
        assert not np.isnan(covariates).any(), "NaN found in covariates"

        logger.info("[SUCCESS] Feature validation passed")

        return returns, covariates, dates

    def get_feature_summary(
        self,
        covariates: np.ndarray,
        dates: np.ndarray
    ) -> pd.DataFrame:
        """
        Get summary statistics for features.

        Args:
            covariates: (T, 6) feature matrix
            dates: (T,) date array

        Returns:
            DataFrame with feature statistics
        """
        df = pd.DataFrame(covariates, columns=FEATURE_NAMES, index=dates)

        summary = df.describe().T
        summary['skew'] = df.skew()
        summary['kurtosis'] = df.kurtosis()

        return summary


if __name__ == '__main__':
    # Test feature engineering
    from data.downloader import MarketDataDownloader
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

    # Summary
    print("\n" + "="*70)
    print("Feature Engineering Summary")
    print("="*70)
    print(f"Date range: {dates[0]} to {dates[-1]}")
    print(f"Total observations: {len(returns)}")
    print(f"\nReturns statistics:")
    print(f"  Mean: {returns.mean():.6f}")
    print(f"  Std:  {returns.std():.6f}")
    print(f"  Min:  {returns.min():.6f}")
    print(f"  Max:  {returns.max():.6f}")

    print(f"\nFeature summary:")
    summary = builder.get_feature_summary(covariates, dates)
    print(summary[['mean', 'std', 'min', 'max']])
