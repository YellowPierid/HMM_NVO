"""
Weekly TVTP-HMM refit script for production use.

This script orchestrates the automated weekly refitting of the TVTP-HMM model.
It downloads fresh market data, builds features using pre-selected covariates,
fits the model, and handles convergence failures gracefully.

Usage:
    python scripts/run_weekly_refit.py [--config CONFIG_PATH] [--verbose]

Examples:
    # Standard weekly run
    python scripts/run_weekly_refit.py

    # Custom configuration
    python scripts/run_weekly_refit.py --config my_config.yaml

    # Verbose logging
    python scripts/run_weekly_refit.py --verbose

Exit Codes:
    0: Model fitted successfully
    1: Hard failure (no data, no previous model, critical error)
    2: Fallback used (convergence failure, loaded previous model)

Automation:
    # Cron job - Run every Sunday at 6 AM
    0 6 * * 0 cd /path/to/HMM_NVO && python scripts/run_weekly_refit.py >> logs/refit.log 2>&1

Author: TVTP-HMM Project
Date: 2026-01-04
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from pipelines.weekly_refit import WeeklyRefitPipeline, RefitConfig


def setup_logging(verbose: bool = False):
    """
    Configure logging with ASCII-safe format.

    Args:
        verbose: Enable DEBUG level logging
    """
    level = logging.DEBUG if verbose else logging.INFO

    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Weekly TVTP-HMM model refit pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/run_weekly_refit.py
  python scripts/run_weekly_refit.py --verbose
  python scripts/run_weekly_refit.py --max-iter 50

Exit Codes:
  0: Model fitted successfully
  1: Hard failure (no data, no previous model, critical error)
  2: Fallback used (convergence failure, loaded previous model)
        """
    )

    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to custom configuration file (YAML format)'
    )

    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose (DEBUG level) logging'
    )

    parser.add_argument(
        '--max-iter',
        type=int,
        default=100,
        help='Maximum EM iterations (default: 100)'
    )

    parser.add_argument(
        '--training-window-days',
        type=int,
        default=756,
        help='Training window in days (default: 756 = 3 years)'
    )

    parser.add_argument(
        '--keep-n-versions',
        type=int,
        default=12,
        help='Number of model versions to keep (default: 12)'
    )

    parser.add_argument(
        '--models-dir',
        type=str,
        default='saved_models/production',
        help='Directory to store models (default: saved_models/production)'
    )

    parser.add_argument(
        '--feature-config',
        type=str,
        default='saved_models/feature_selection/selection_results_latest.pkl',
        help='Path to feature selection results'
    )

    return parser.parse_args()


def main():
    """Main entry point for weekly refit script."""
    args = parse_args()

    # Setup logging
    setup_logging(verbose=args.verbose)
    logger = logging.getLogger(__name__)

    # Create configuration
    if args.config is not None:
        # TODO: Load YAML config file if provided
        logger.info(f"[INFO] Loading configuration from {args.config}")
        raise NotImplementedError("YAML config loading not yet implemented")
    else:
        # Use command-line arguments
        config = RefitConfig(
            training_window_days=args.training_window_days,
            max_iter=args.max_iter,
            keep_n_versions=args.keep_n_versions,
            models_dir=args.models_dir,
            feature_config_path=args.feature_config
        )

    logger.info("[INFO] Configuration:")
    logger.info(f"  Training window: {config.training_window_days} days")
    logger.info(f"  Max iterations: {config.max_iter}")
    logger.info(f"  Models directory: {config.models_dir}")
    logger.info(f"  Feature config: {config.feature_config_path}")

    # Create pipeline
    pipeline = WeeklyRefitPipeline(config)

    try:
        # Run pipeline
        result = pipeline.run()

        # Determine exit code
        if result['fallback_used']:
            logger.warning("[WARN] Pipeline completed with fallback model")
            logger.warning("[WARN] Exit code: 2 (fallback used)")
            sys.exit(2)
        else:
            logger.info("[SUCCESS] Pipeline completed successfully")
            logger.info("[INFO] Exit code: 0 (success)")
            sys.exit(0)

    except Exception as e:
        logger.error(f"[ERROR] Pipeline failed with exception: {e}")
        logger.error("[ERROR] Exit code: 1 (hard failure)")
        sys.exit(1)


if __name__ == '__main__':
    main()
