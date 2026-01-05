"""
Monte Carlo simulation script for TVTP-HMM scenarios.

This script generates forward-looking scenarios from a fitted TVTP-HMM model,
computing regime-aware risk metrics for portfolio stress testing.

Usage:
    python scripts/run_monte_carlo.py [OPTIONS]

Examples:
    # Standard 3-month simulation
    python scripts/run_monte_carlo.py \
        --model saved_models/production/tvtp_hmm_20260104.pkl \
        --scenarios 1000 \
        --horizon 63

    # Long-horizon with more scenarios
    python scripts/run_monte_carlo.py \
        --model saved_models/production/tvtp_hmm_20260104.pkl \
        --scenarios 5000 \
        --horizon 126 \
        --output results/mc_6month.pkl

Author: TVTP-HMM Project
Date: 2026-01-04
"""

import argparse
import logging
import sys
import pickle
import json
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from analysis.monte_carlo import MonteCarloSimulator
from data.downloader import MarketDataDownloader
from data.feature_builder import FeatureBuilder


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
        description='Monte Carlo simulation for TVTP-HMM',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Standard 3-month simulation
  python scripts/run_monte_carlo.py --model MODEL.pkl --scenarios 1000 --horizon 63

  # Long horizon with more scenarios
  python scripts/run_monte_carlo.py --scenarios 5000 --horizon 126

  # Save results
  python scripts/run_monte_carlo.py --output results/simulation.pkl
        """
    )

    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Path to fitted TVTP-HMM model (.pkl)'
    )

    parser.add_argument(
        '--scenarios',
        type=int,
        default=1000,
        help='Number of scenarios to generate (default: 1000)'
    )

    parser.add_argument(
        '--horizon',
        type=int,
        default=63,
        help='Forecast horizon in trading days (default: 63 = ~3 months)'
    )

    parser.add_argument(
        '--output',
        type=str,
        help='Output path for results (.pkl, .csv, or .json)'
    )

    parser.add_argument(
        '--seed',
        type=int,
        help='Random seed for reproducibility'
    )

    parser.add_argument(
        '--n-jobs',
        type=int,
        default=-1,
        help='Number of parallel workers (default: -1 = all CPUs)'
    )

    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose (DEBUG level) logging'
    )

    return parser.parse_args()


def print_metrics(result):
    """Print formatted risk metrics to console."""
    metrics = result.metrics

    print("\n" + "="*70)
    print("MONTE CARLO SIMULATION RESULTS")
    print("="*70)
    print(f"\nSimulation Date: {result.simulation_date}")
    print(f"Model Version:   {result.model_version}")
    print(f"Scenarios:       {result.n_scenarios:,}")
    print(f"Horizon:         {result.horizon_days} trading days (~{result.horizon_days/21:.1f} months)")
    if result.random_seed is not None:
        print(f"Random Seed:     {result.random_seed}")

    print("\n" + "-"*70)
    print("STANDARD RISK METRICS")
    print("-"*70)
    print(f"  VaR 95%:              {metrics['var_95']:>8.2%}")
    print(f"  VaR 99%:              {metrics['var_99']:>8.2%}")
    print(f"  CVaR 95%:             {metrics['cvar_95']:>8.2%}")
    print(f"  CVaR 99%:             {metrics['cvar_99']:>8.2%}")
    print(f"  Mean Return:          {metrics['mean_return']:>8.2%}")
    print(f"  Return Volatility:    {metrics['std_return']:>8.2%}")
    print(f"  Max Drawdown (mean):  {metrics['max_drawdown_mean']:>8.2%}")
    print(f"  Max Drawdown (95th):  {metrics['max_drawdown_95']:>8.2%}")
    print(f"  P(Loss > 10%):        {metrics['prob_loss_10']:>8.2%}")
    print(f"  P(Loss > 20%):        {metrics['prob_loss_20']:>8.2%}")
    print(f"  P(Loss > 30%):        {metrics['prob_loss_30']:>8.2%}")

    print("\n" + "-"*70)
    print("REGIME-AWARE METRICS")
    print("-"*70)
    print(f"  P(Regime Transition):  {metrics['prob_regime_transition']:>7.2%}")
    print(f"  Expected Transitions:  {metrics['expected_transitions']:>7.2f}")

    print(f"\n  Ending Regime Probabilities:")
    for i in range(3):  # Assume 3 states
        prob = metrics.get(f'prob_end_regime_{i}', 0)
        print(f"    Regime {i}:  {prob:>7.2%}")

    print(f"\n  Expected Time in Regime:")
    for i in range(3):
        time_pct = metrics.get(f'expected_time_regime_{i}', 0)
        print(f"    Regime {i}:  {time_pct:>7.2%}")

    print(f"\n  Conditional Returns (by Ending Regime):")
    for i in range(3):
        cond_return = metrics.get(f'return_given_regime_{i}', float('nan'))
        if not pd.isna(cond_return):
            print(f"    Return | End Regime {i}:  {cond_return:>7.2%}")
        else:
            print(f"    Return | End Regime {i}:  {'N/A':>7}")

    print("\n" + "="*70)


def main():
    """Main entry point for Monte Carlo simulation script."""
    args = parse_args()

    # Setup logging
    setup_logging(verbose=args.verbose)
    logger = logging.getLogger(__name__)

    logger.info("[INFO] Starting Monte Carlo simulation")

    # Load model
    logger.info(f"[INFO] Loading model: {args.model}")
    with open(args.model, 'rb') as f:
        model = pickle.load(f)

    # Download and prepare data
    logger.info("[INFO] Downloading historical data for simulation")
    downloader = MarketDataDownloader()

    # Get recent data (last 2 years for covariate model fitting)
    import pandas as pd
    end_date = pd.Timestamp.now()
    start_date = end_date - pd.Timedelta(days=756)  # ~3 years

    raw_data = downloader.download_all(
        start_date=start_date.strftime('%Y-%m-%d'),
        end_date=end_date.strftime('%Y-%m-%d')
    )

    # Build features
    logger.info("[INFO] Building feature matrix")
    feature_builder = FeatureBuilder()
    returns, covariates_full, dates = feature_builder.build_features(raw_data)

    # Load feature selection results to get selected feature indices
    logger.info("[INFO] Loading feature selection results")
    selection_path = Path('saved_models/feature_selection/selection_results_latest.pkl')
    if not selection_path.exists():
        logger.error("[ERROR] Feature selection results not found. Run feature selection first.")
        sys.exit(1)

    with open(selection_path, 'rb') as f:
        selection_results = pickle.load(f)

    selected_indices = selection_results.selected_indices
    selected_features = selection_results.selected_features
    logger.info(f"[INFO] Using selected features: {selected_features}")
    logger.info(f"[INFO] Feature indices: {selected_indices}")

    # Select only the chosen features
    covariates = covariates_full[:, selected_indices]
    logger.info(f"[INFO] Covariate matrix shape: {covariates.shape} (down from {covariates_full.shape})")

    # Prepare historical data
    historical_data = {
        'returns': returns,
        'covariates': covariates,
        'dates': dates
    }

    # Initialize simulator
    logger.info("[INFO] Initializing Monte Carlo simulator")
    simulator = MonteCarloSimulator(model, historical_data)

    # Fit covariate model
    logger.info("[INFO] Fitting VAR(1) covariate model")
    simulator.fit_covariate_model()

    # Run simulation
    logger.info(f"[INFO] Generating {args.scenarios} scenarios (horizon={args.horizon} days)")
    result = simulator.simulate_scenarios(
        n_scenarios=args.scenarios,
        horizon_days=args.horizon,
        random_state=args.seed,
        n_jobs=args.n_jobs
    )

    # Print results
    print_metrics(result)

    # Save results if requested
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if output_path.suffix == '.pkl':
            result.save(str(output_path))
        elif output_path.suffix == '.csv':
            df = result.to_dataframe()
            df.to_csv(output_path, index=False)
            logger.info(f"[SUCCESS] Saved results: {output_path}")
        elif output_path.suffix == '.json':
            with open(output_path, 'w') as f:
                json.dump(result.metrics, f, indent=2)
            logger.info(f"[SUCCESS] Saved metrics: {output_path}")
        else:
            logger.warning(f"[WARN] Unknown output format: {output_path.suffix}")

    logger.info("[SUCCESS] Monte Carlo simulation completed")


if __name__ == '__main__':
    # Import pandas here for isna check
    import pandas as pd
    main()
