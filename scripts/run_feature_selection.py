"""
Script to run feature selection on NVO data.

This script demonstrates the feature selection process and saves results
for analysis.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
from datetime import datetime

from data.downloader import MarketDataDownloader
from data.feature_builder import FeatureBuilder
from analysis.feature_selection import FeatureSelector
from models.tvtp_hmm import TVTPHMM
from config.settings import FEATURE_NAMES, N_STATES, MODELS_DIR
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Run feature selection pipeline."""

    logger.info("="* 60)
    logger.info("FEATURE SELECTION FOR TVTP-HMM")
    logger.info("="* 60)

    # Step 1: Download data
    logger.info("\n[INFO] Step 1: Downloading market data...")
    downloader = MarketDataDownloader()

    try:
        raw_data = downloader.download_all(
            start_date='2019-01-01',
            end_date=datetime.now().strftime('%Y-%m-%d')
        )
        logger.info("[SUCCESS] Data download complete")
    except Exception as e:
        logger.error(f"[ERROR] Data download failed: {e}")
        return

    # Step 2: Build features
    logger.info("\n[INFO] Step 2: Building feature matrix...")
    builder = FeatureBuilder()

    try:
        returns, covariates, dates = builder.build_features(raw_data)
        logger.info(f"[SUCCESS] Features built: returns={returns.shape}, "
                   f"covariates={covariates.shape}")

        # Display feature summary
        summary = builder.get_feature_summary(covariates, dates)
        logger.info(f"\nFeature Summary:\n{summary}")
    except Exception as e:
        logger.error(f"[ERROR] Feature building failed: {e}")
        return

    # Step 3: Run feature selection
    logger.info("\n[INFO] Step 3: Running greedy forward feature selection...")
    logger.info(f"Available features: {FEATURE_NAMES}")

    selector = FeatureSelector(
        improvement_threshold=0.005,  # 0.5% minimum improvement
        n_cv_folds=3,  # Reduced to 3 for faster initial testing
        max_iter=50,   # Reduced iterations during selection
        convergence_failure_penalty=0.45,
        convergence_failure_threshold=0.5,
        random_state=42
    )

    try:
        result = selector.fit(
            returns=returns,
            covariates=covariates,
            dates=dates,
            feature_names=FEATURE_NAMES,
            model_class=TVTPHMM,
            n_states=N_STATES
        )

        logger.info("\n[SUCCESS] Feature selection complete!")

    except Exception as e:
        logger.error(f"[ERROR] Feature selection failed: {e}")
        import traceback
        traceback.print_exc()
        return

    # Step 4: Display results
    logger.info("\n" + "="*60)
    logger.info("FEATURE SELECTION RESULTS")
    logger.info("="*60)

    logger.info(f"\nSelected Features ({len(result.selected_features)}/{result.n_features_original}):")
    for i, feat in enumerate(result.selected_features, 1):
        logger.info(f"  {i}. {feat}")

    logger.info(f"\nPerformance:")
    logger.info(f"  Final Training AUC: {result.final_auc:.4f}")
    logger.info(f"  Test Set AUC: {result.test_set_performance['avg_transition_auc']:.4f}")
    logger.info(f"  Test Set Std: {result.test_set_performance['std_transition_auc']:.4f}")

    logger.info(f"\nConvergence Statistics:")
    logger.info(f"  Total Evaluations: {result.convergence_stats['total_evaluations']}")
    logger.info(f"  Total Failures: {result.convergence_stats['total_failures']}")
    logger.info(f"  Failure Rate: "
               f"{result.convergence_stats['total_failures']/max(result.convergence_stats['total_evaluations'],1):.2%}")

    logger.info(f"\nFeature Rankings:")
    print(result.get_feature_importance().to_string(index=False))

    # Step 5: Save results
    logger.info("\n[INFO] Step 5: Saving results...")

    save_dir = MODELS_DIR / 'feature_selection'
    save_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # Save plot
    plot_path = save_dir / f'selection_history_{timestamp}.png'
    try:
        result.plot_selection_history(save_path=str(plot_path))
        logger.info(f"[SUCCESS] Plot saved to {plot_path}")
    except Exception as e:
        logger.warning(f"[WARN] Plot save failed: {e}")

    # Save rankings
    rankings_path = save_dir / f'feature_rankings_{timestamp}.csv'
    try:
        result.get_feature_importance().to_csv(rankings_path, index=False)
        logger.info(f"[SUCCESS] Rankings saved to {rankings_path}")
    except Exception as e:
        logger.warning(f"[WARN] Rankings save failed: {e}")

    # Save results object
    results_path = save_dir / f'selection_results_{timestamp}.pkl'
    try:
        import joblib
        joblib.dump(result, results_path)
        logger.info(f"[SUCCESS] Results object saved to {results_path}")
    except Exception as e:
        logger.warning(f"[WARN] Results save failed: {e}")

    # Step 6: Fit final model with selected features
    logger.info("\n[INFO] Step 6: Fitting final production model with selected features...")

    try:
        final_model = result.fit_final_model(
            returns=returns,
            covariates=covariates,
            model_class=TVTPHMM,
            max_iter=100,  # Full iterations for production
            n_states=N_STATES
        )

        logger.info(f"[SUCCESS] Final model fitted successfully")
        logger.info(f"  Log-Likelihood: {final_model.log_likelihood_:.2f}")
        logger.info(f"  AIC: {final_model.aic_:.2f}")
        logger.info(f"  BIC: {final_model.bic_:.2f}")

        # Save final model
        final_model_path = save_dir / f'final_model_{timestamp}.pkl'
        import joblib
        joblib.dump(final_model, final_model_path)
        logger.info(f"[SUCCESS] Final model saved to {final_model_path}")

    except Exception as e:
        logger.error(f"[ERROR] Final model fitting failed: {e}")
        import traceback
        traceback.print_exc()

    logger.info("\n" + "="*60)
    logger.info("FEATURE SELECTION PIPELINE COMPLETE")
    logger.info("="*60)


if __name__ == '__main__':
    main()
