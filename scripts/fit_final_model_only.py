"""
Quick script to fit final production model with selected features.
This script bypasses the full feature selection and directly fits the final model.
"""

import logging
import sys
from pathlib import Path
import joblib
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from data.downloader import MarketDataDownloader
from data.feature_builder import FeatureBuilder
from models.tvtp_hmm import TVTPHMM

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Constants
SELECTED_FEATURES = ['vix_zscore', 'volume_ratio', 'nvo_vs_xlv', 'vix_change_5d']
SELECTED_INDICES = [0, 5, 3, 1]  # Corresponding indices
N_STATES = 3
MAX_ITER = 100

def main():
    logger.info("=" * 60)
    logger.info("FITTING FINAL PRODUCTION MODEL")
    logger.info("=" * 60)

    # Step 1: Load data
    logger.info("\n[INFO] Step 1: Loading market data...")
    downloader = MarketDataDownloader()
    from datetime import datetime
    raw_data = downloader.download_all(
        start_date='2019-01-01',
        end_date=datetime.now().strftime('%Y-%m-%d')
    )
    logger.info(f"[SUCCESS] Loaded data: {len(raw_data)} symbols")

    # Step 2: Build features
    logger.info("\n[INFO] Step 2: Building feature matrix...")
    builder = FeatureBuilder()
    returns, covariates, dates = builder.build_features(raw_data)

    logger.info(f"[SUCCESS] Features built: returns={returns.shape}, covariates={covariates.shape}")
    logger.info(f"  Feature names: {SELECTED_FEATURES}")

    # Step 3: Select features
    logger.info(f"\n[INFO] Step 3: Selecting features: {SELECTED_FEATURES}")
    selected_covariates = covariates[:, SELECTED_INDICES]
    logger.info(f"[SUCCESS] Selected covariates shape: {selected_covariates.shape}")

    # Ensure 2-d array
    if selected_covariates.ndim == 1:
        selected_covariates = selected_covariates.reshape(-1, 1)

    # Step 4: Initialize model
    logger.info(f"\n[INFO] Step 4: Initializing TVTP-HMM model...")
    logger.info(f"  n_states={N_STATES}, n_features={len(SELECTED_INDICES)}")

    model = TVTPHMM(
        n_states=N_STATES,
        n_features=len(SELECTED_INDICES),
        emission_type='student_t',
        init_strategy='diagonal',
        random_state=42
    )
    logger.info("[SUCCESS] Model initialized")

    # Step 5: Fit model
    logger.info(f"\n[INFO] Step 5: Fitting model with {MAX_ITER} iterations...")
    logger.info("  (This may take several minutes)")

    model.fit(returns, selected_covariates, max_iter=MAX_ITER, verbose=True)

    logger.info("[SUCCESS] Model fitting complete")
    logger.info(f"  Log-Likelihood: {model.log_likelihood_:.2f}")
    logger.info(f"  AIC: {model.aic_:.2f}")
    logger.info(f"  BIC: {model.bic_:.2f}")

    # Step 6: Save model
    logger.info("\n[INFO] Step 6: Saving model...")
    save_dir = project_root / 'saved_models' / 'feature_selection'
    save_dir.mkdir(parents=True, exist_ok=True)

    from datetime import datetime
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    model_path = save_dir / f'final_model_{timestamp}.pkl'
    joblib.dump(model, model_path)
    logger.info(f"[SUCCESS] Model saved to {model_path}")

    # Also save as latest
    latest_path = save_dir / 'final_model_latest.pkl'
    joblib.dump(model, latest_path)
    logger.info(f"[SUCCESS] Model saved to {latest_path}")

    logger.info("\n" + "=" * 60)
    logger.info("FINAL MODEL FITTING COMPLETE")
    logger.info("=" * 60)

    return model

if __name__ == '__main__':
    main()
