"""
Performance benchmarking script for TVTP-HMM training.

This script profiles the complete training pipeline to identify bottlenecks
and provide optimization suggestions.

Usage:
    python scripts/benchmark_training.py [OPTIONS]

Examples:
    # Benchmark full pipeline
    python scripts/benchmark_training.py --profile-type full

    # Benchmark model fitting only
    python scripts/benchmark_training.py --profile-type model

    # Benchmark with specific data size
    python scripts/benchmark_training.py --n-observations 756

Author: TVTP-HMM Project
Date: 2026-01-04
"""

import argparse
import logging
import sys
import json
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from analysis.benchmark import PerformanceBenchmark, BenchmarkReport
from data.downloader import MarketDataDownloader
from data.feature_builder import FeatureBuilder
from models.tvtp_hmm import TVTPHMM


def setup_logging(verbose: bool = False):
    """Configure logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Benchmark TVTP-HMM training performance',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        '--profile-type',
        choices=['full', 'model', 'data'],
        default='full',
        help='What to profile (default: full pipeline)'
    )

    parser.add_argument(
        '--n-observations',
        type=int,
        default=756,
        help='Number of observations to use (default: 756 = 3 years)'
    )

    parser.add_argument(
        '--n-states',
        type=int,
        default=3,
        help='Number of HMM states (default: 3)'
    )

    parser.add_argument(
        '--max-iter',
        type=int,
        default=100,
        help='Max EM iterations (default: 100)'
    )

    parser.add_argument(
        '--output',
        type=str,
        help='Save benchmark results to JSON file'
    )

    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )

    return parser.parse_args()


def benchmark_full_pipeline(args):
    """Benchmark complete training pipeline."""
    logger = logging.getLogger(__name__)

    benchmark = PerformanceBenchmark("Full Training Pipeline")

    with benchmark:
        # Data download
        logger.info("[INFO] Benchmarking data download")
        benchmark.start("data_download")
        downloader = MarketDataDownloader()

        import pandas as pd
        end_date = pd.Timestamp.now()
        start_date = end_date - pd.Timedelta(days=args.n_observations * 2)

        raw_data = downloader.download(
            start_date=start_date.strftime('%Y-%m-%d'),
            end_date=end_date.strftime('%Y-%m-%d')
        )
        benchmark.stop("data_download")

        # Feature building
        logger.info("[INFO] Benchmarking feature building")
        benchmark.start("feature_building")
        feature_builder = FeatureBuilder()
        returns, covariates, dates = feature_builder.build_features(raw_data)
        benchmark.stop("feature_building")

        # Trim to requested size
        returns = returns[-args.n_observations:]
        covariates = covariates[-args.n_observations:, :]
        dates = dates[-args.n_observations:]

        logger.info(f"[INFO] Using {len(returns)} observations, {covariates.shape[1]} features")

        # Model fitting
        logger.info("[INFO] Benchmarking model fitting")
        benchmark.start("model_fitting")

        model = TVTPHMM(
            n_states=args.n_states,
            max_iter=args.max_iter
        )

        # Fit with benchmark instrumentation
        model.fit(returns, covariates)

        benchmark.stop("model_fitting")

    return benchmark


def benchmark_model_only(args):
    """Benchmark model fitting only (with synthetic data)."""
    logger = logging.getLogger(__name__)
    logger.info("[INFO] Generating synthetic data for model benchmark")

    from tests.synthetic_tvtp import generate_simple_tvtp_data
    import numpy as np

    # Generate synthetic data
    returns, covariates, dates, _ = generate_simple_tvtp_data(
        T=args.n_observations,
        n_features=6,
        random_state=42
    )

    benchmark = PerformanceBenchmark("Model Fitting Only")

    with benchmark:
        benchmark.start("model_fitting")

        model = TVTPHMM(
            n_states=args.n_states,
            max_iter=args.max_iter
        )

        model.fit(returns, covariates)

        benchmark.stop("model_fitting")

    return benchmark


def benchmark_data_only(args):
    """Benchmark data pipeline only (download + features)."""
    logger = logging.getLogger(__name__)

    benchmark = PerformanceBenchmark("Data Pipeline Only")

    with benchmark:
        # Data download
        logger.info("[INFO] Benchmarking data download")
        benchmark.start("data_download")
        downloader = MarketDataDownloader()

        import pandas as pd
        end_date = pd.Timestamp.now()
        start_date = end_date - pd.Timedelta(days=args.n_observations * 2)

        raw_data = downloader.download(
            start_date=start_date.strftime('%Y-%m-%d'),
            end_date=end_date.strftime('%Y-%m-%d')
        )
        benchmark.stop("data_download")

        # Feature building
        logger.info("[INFO] Benchmarking feature building")
        benchmark.start("feature_building")
        feature_builder = FeatureBuilder()
        returns, covariates, dates = feature_builder.build_features(raw_data)
        benchmark.stop("feature_building")

    return benchmark


def main():
    """Main entry point."""
    args = parse_args()

    setup_logging(verbose=args.verbose)
    logger = logging.getLogger(__name__)

    logger.info(f"[INFO] Starting benchmark: {args.profile_type}")

    # Run appropriate benchmark
    if args.profile_type == 'full':
        benchmark = benchmark_full_pipeline(args)
    elif args.profile_type == 'model':
        benchmark = benchmark_model_only(args)
    elif args.profile_type == 'data':
        benchmark = benchmark_data_only(args)
    else:
        logger.error(f"[ERROR] Unknown profile type: {args.profile_type}")
        sys.exit(1)

    # Generate and print report
    report = BenchmarkReport(benchmark)
    report.print()

    # Save results if requested
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            json.dump(report.to_dict(), f, indent=2)

        logger.info(f"[SUCCESS] Saved benchmark results: {output_path}")


if __name__ == '__main__':
    main()
