# Performance Benchmarking Design - TVTP-HMM Profiling & Optimization

**Date**: 2026-01-04
**Phase**: 4.4
**Status**: Design Complete

---

## Overview

This document specifies the design for a performance benchmarking module that profiles TVTP-HMM training to identify bottlenecks and guide optimization efforts. The goal is to ensure weekly model refits complete in <10 minutes.

**Key Requirements:**
- Component-level timing (data download, feature building, EM algorithm)
- Per-iteration EM profiling (E-step, M-step breakdown)
- Actionable optimization suggestions based on bottlenecks
- Text-based reports for developer analysis
- Minimal profiling overhead (<1% of runtime)

---

## Architecture Overview

### Core Components

1. **PerformanceBenchmark** - Main profiling class with context manager support
2. **BenchmarkReport** - Formatted text report generator
3. **OptimizationSuggestions** - Rule-based optimization recommendations

### Profiling Scope

```
Full Pipeline Timing:
├── Data Download (MarketDataDownloader)
├── Feature Building (FeatureBuilder)
└── Model Fitting (TVTPHMM.fit)
    ├── EM Iterations (per-iteration timing)
    │   ├── E-Step
    │   │   ├── Hamilton Filter (forward pass)
    │   │   └── Kim Smoother (backward pass)
    │   └── M-Step
    │       ├── Emission Parameter Updates
    │       └── Transition Weight Updates
    └── Convergence Check
```

### Design Principles

- **Context manager pattern**: Clean timing with `with` statement
- **Component-level granularity**: Focus on major operations, not individual lines
- **Minimal overhead**: Timing calls add <1% to total runtime
- **Actionable output**: Include specific optimization suggestions
- **ASCII-safe**: Text-based reports (no emojis, Unicode)

---

## PerformanceBenchmark Implementation

### Class Structure

```python
class PerformanceBenchmark:
    """
    Performance profiling for TVTP-HMM training pipeline.

    Tracks component-level timing and provides optimization suggestions.
    Uses context manager pattern for automatic start/stop.
    """

    def __init__(self, name: str = "TVTP-HMM Benchmark"):
        """
        Initialize benchmark profiler.

        Args:
            name: Descriptive name for this benchmark run
        """
        self.name = name
        self.timings = {}               # {component_name: duration_seconds}
        self.iteration_timings = []     # Per-EM-iteration breakdown
        self.active_timers = {}         # Stack for nested timing
        self.start_time = None
        self.end_time = None

    def start(self, component: str):
        """
        Start timing a component.

        Supports nested timing (e.g., hamilton_filter within e_step).

        Args:
            component: Component identifier (e.g., 'data_download', 'e_step')
        """
        self.active_timers[component] = time.perf_counter()

    def stop(self, component: str):
        """
        Stop timing and record duration.

        Accumulates time if component called multiple times (e.g., per iteration).

        Args:
            component: Component identifier matching start() call
        """
        if component in self.active_timers:
            elapsed = time.perf_counter() - self.active_timers[component]
            self.timings[component] = self.timings.get(component, 0) + elapsed
            del self.active_timers[component]

    def record_iteration(self, iteration: int, breakdown: Dict[str, float]):
        """
        Record timing for single EM iteration.

        Args:
            iteration: Iteration number (0-indexed)
            breakdown: Dictionary with per-component times for this iteration
                      e.g., {'e_step': 2.1, 'm_step': 0.8, 'log_likelihood': -123.4}
        """
        self.iteration_timings.append({
            'iteration': iteration,
            **breakdown
        })

    def __enter__(self):
        """Context manager entry - start total timer."""
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - stop total timer."""
        self.end_time = time.perf_counter()

    def total_time(self) -> float:
        """
        Total elapsed time for benchmark.

        Returns:
            Duration in seconds
        """
        if self.start_time is None or self.end_time is None:
            return 0.0
        return self.end_time - self.start_time
```

### Usage Pattern

```python
from analysis.benchmark import PerformanceBenchmark

# Create benchmark instance
benchmark = PerformanceBenchmark("Weekly Refit Benchmark")

# Use context manager for total timing
with benchmark:
    # Time data download
    benchmark.start("data_download")
    raw_data = downloader.download()
    benchmark.stop("data_download")

    # Time feature building
    benchmark.start("feature_building")
    returns, covariates, dates = feature_builder.build(raw_data)
    benchmark.stop("feature_building")

    # Time model fitting (with nested instrumentation)
    benchmark.start("model_fitting")
    model = TVTPHMM(n_states=3, n_features=6)
    model.fit(returns, covariates, benchmark=benchmark)  # Pass benchmark to fit()
    benchmark.stop("model_fitting")

# Generate and print report
report = BenchmarkReport(benchmark)
report.print()
```

---

## Integration with TVTP-HMM

### Instrumented fit() Method

```python
# Modify models/tvtp_hmm.py

class TVTPHMM:
    def fit(
        self,
        returns: np.ndarray,
        covariates: np.ndarray,
        max_iter: int = 100,
        tol: float = 1e-6,
        method: str = 'em',
        verbose: bool = True,
        benchmark: PerformanceBenchmark = None  # NEW: Optional profiling
    ) -> 'TVTPHMM':
        """
        Fit TVTP-HMM via EM algorithm with optional performance profiling.

        Args:
            benchmark: Optional PerformanceBenchmark instance for profiling
        """

        # EM algorithm loop
        for iteration in range(max_iter):
            iter_start = time.perf_counter()

            # === E-STEP ===
            if benchmark:
                benchmark.start('e_step')
                benchmark.start('hamilton_filter')

            xi, log_likelihood = self._hamilton_filter(returns, covariates)

            if benchmark:
                benchmark.stop('hamilton_filter')
                benchmark.start('kim_smoother')

            gamma, xi_joint = self._kim_smoother(returns, covariates, xi)

            if benchmark:
                benchmark.stop('kim_smoother')
                benchmark.stop('e_step')

            # === M-STEP ===
            if benchmark:
                benchmark.start('m_step')
                benchmark.start('emission_updates')

            self.emissions.update_from_posteriors(returns, gamma)

            if benchmark:
                benchmark.stop('emission_updates')
                benchmark.start('transition_updates')

            grads = self._compute_gradients(returns, covariates, gamma, xi_joint)
            self.transitions.W += 0.01 * grads['W']

            if benchmark:
                benchmark.stop('transition_updates')
                benchmark.stop('m_step')

            # Update initial distribution
            self.pi = gamma[0] / gamma[0].sum()

            # Record iteration timing
            if benchmark:
                iter_time = time.perf_counter() - iter_start
                benchmark.record_iteration(iteration, {
                    'total': iter_time,
                    'log_likelihood': log_likelihood
                })

            # Convergence check
            if abs(log_likelihood - prev_ll) < tol:
                break
            prev_ll = log_likelihood
```

**Key Integration Points:**
- Optional `benchmark` parameter (backward compatible)
- Instrumentation only active when benchmark provided
- Nested timing for E-step and M-step components
- Per-iteration recording for trend analysis

---

## BenchmarkReport Format

### Report Structure

```python
class BenchmarkReport:
    """
    Generate formatted performance report with optimization suggestions.
    """

    def __init__(self, benchmark: PerformanceBenchmark):
        """
        Initialize report generator.

        Args:
            benchmark: Completed PerformanceBenchmark instance
        """
        self.benchmark = benchmark
        self.suggestions = OptimizationSuggestions(benchmark)

    def print(self, verbose: bool = True):
        """
        Print formatted report to console.

        Args:
            verbose: Include detailed iteration analysis
        """
        print("=" * 60)
        print(f"{self.benchmark.name.upper()}")
        print("=" * 60)
        print()

        # Total time
        total = self.benchmark.total_time()
        print(f"Total Pipeline Time: {format_time(total)}")
        print()

        # Component breakdown
        print(self._format_component_table())
        print()

        # EM iteration analysis
        if verbose and self.benchmark.iteration_timings:
            print(self._format_iteration_analysis())
            print()

        # Bottleneck identification
        print(self._format_bottlenecks())
        print()

        # Optimization suggestions
        print(self._format_suggestions())
        print()

        # Performance target check
        print(self._format_target_check())
        print("=" * 60)

    def _format_component_table(self) -> str:
        """Format component timing table."""

    def _format_iteration_analysis(self) -> str:
        """Analyze EM iteration timings."""

    def _format_bottlenecks(self) -> str:
        """Identify and format bottlenecks."""

    def _format_suggestions(self) -> str:
        """Format optimization recommendations."""

    def _format_target_check(self) -> str:
        """Check against <10 minute target."""
```

### Example Report Output

```
============================================================
TVTP-HMM TRAINING BENCHMARK
============================================================

Total Pipeline Time: 8m 32s (512.4 seconds)

COMPONENT BREAKDOWN:
------------------------------------------------------------
Component                    Time        % Total    Status
------------------------------------------------------------
Data Download               12.3s         2.4%      [OK]
Feature Building             3.7s         0.7%      [OK]
Model Fitting              496.4s        96.9%      [WARN]
  EM Algorithm             491.2s        95.9%
    E-Step                 387.5s        75.6%      [SLOW]
      Hamilton Filter      289.3s        56.5%      [BOTTLENECK]
      Kim Smoother          98.2s        19.2%      [OK]
    M-Step                 103.7s        20.2%      [OK]
      Emission Updates      18.4s         3.6%      [OK]
      Transition Updates    85.3s        16.7%      [SLOW]
------------------------------------------------------------

EM ITERATION ANALYSIS:
------------------------------------------------------------
Iterations Completed: 52
Average per Iteration: 9.45s
First 10 iterations:    11.2s (slower - initialization)
Last 10 iterations:      8.1s (faster - convergence)

Iteration Time Trend: Decreasing (good)
Convergence Efficiency: 52 iterations (acceptable)

BOTTLENECK IDENTIFICATION:
------------------------------------------------------------
[CRITICAL] Hamilton Filter: 56.5% of total time (289.3s)
  - Currently using Python implementation
  - Consider: Numba JIT compilation (expected 3-5x speedup)
  - Potential time savings: ~200-240s

[WARN] Transition Weight Updates: 16.7% of total time (85.3s)
  - Gradient computation not optimized
  - Consider: Vectorized operations or JAX autodiff
  - Potential time savings: ~40-50s

OPTIMIZATION SUGGESTIONS:
------------------------------------------------------------
[HIGH PRIORITY]
  1. Enable Numba JIT for Hamilton Filter
     - Estimated speedup: 3-5x
     - Projected total time: 3-4 minutes (meets <10min target)
     - Implementation: Already available in inference/hamilton_filter.py
     - Effort: Low (already implemented, just enable)

[MEDIUM PRIORITY]
  2. Optimize transition weight gradient computation
     - Estimated speedup: 1.5-2x for M-step
     - Implementation: Vectorize with numpy einsum
     - Effort: Medium (code refactoring needed)

[LOW PRIORITY]
  3. Cache repeated covariate computations
     - Minor savings (~5-10s)
     - Only if needed after other optimizations
     - Effort: Low (add memoization)

PERFORMANCE TARGET: <10 minutes (600 seconds)
------------------------------------------------------------
Current:      512.4s  [WARN - Close to limit]
After Numba:  ~220s   [OK - Well within target]

============================================================
```

---

## Optimization Suggestions

### OptimizationSuggestions Class

```python
class OptimizationSuggestions:
    """
    Rule-based optimization recommendations based on profiling results.
    """

    def __init__(self, benchmark: PerformanceBenchmark):
        self.benchmark = benchmark
        self.suggestions = []
        self._analyze()

    def _analyze(self):
        """Analyze timings and generate suggestions."""
        total_time = self.benchmark.total_time()

        # Check each component against thresholds
        for component, duration in self.benchmark.timings.items():
            pct = (duration / total_time) * 100

            # Apply optimization rules
            self._apply_rules(component, duration, pct, total_time)

    def _apply_rules(
        self,
        component: str,
        duration: float,
        pct: float,
        total_time: float
    ):
        """Apply optimization rules based on component performance."""

        # Rule 1: Hamilton Filter bottleneck
        if 'hamilton_filter' in component.lower() and pct > 40:
            self._suggest_numba_hamilton_filter(duration, pct)

        # Rule 2: Slow EM convergence
        if len(self.benchmark.iteration_timings) > 80:
            self._suggest_better_initialization()

        # Rule 3: Transition updates slow
        if 'transition' in component.lower() and pct > 15:
            self._suggest_vectorize_transitions(duration, pct)

        # Rule 4: Data download slow
        if 'download' in component.lower() and duration > 30:
            self._suggest_cache_optimization()

        # Rule 5: Kim smoother slow
        if 'smoother' in component.lower() and pct > 25:
            self._suggest_log_space_smoother(duration, pct)
```

### Optimization Rules Table

| Condition | Suggestion | Priority | Expected Speedup |
|-----------|------------|----------|------------------|
| Hamilton filter >40% of time | Enable Numba JIT | HIGH | 3-5x |
| >80 EM iterations | Better initialization | MEDIUM | 1.3-1.5x |
| Transition updates >15% of time | Vectorize gradients | MEDIUM | 1.5-2x |
| Data download >30s | Check cache config | LOW | Variable |
| Kim smoother >25% of time | Use log-space variant | MEDIUM | 1.3-1.7x |
| Total time >600s | Review all suggestions | CRITICAL | N/A |

### Suggestion Details

**High Priority: Numba JIT for Hamilton Filter**

```python
def _suggest_numba_hamilton_filter(self, duration: float, pct: float):
    """Suggest Numba JIT compilation for Hamilton filter."""
    expected_speedup = 4.0  # Conservative estimate (3-5x range)
    time_savings = duration * (1 - 1/expected_speedup)

    self.suggestions.append({
        'priority': 'HIGH',
        'component': 'Hamilton Filter',
        'issue': f'{pct:.1f}% of total time ({duration:.1f}s)',
        'recommendation': 'Enable Numba JIT compilation',
        'implementation': 'Use hamilton_filter_numba() from inference/hamilton_filter.py',
        'expected_speedup': f'{expected_speedup}x',
        'time_savings': f'{time_savings:.1f}s',
        'effort': 'Low (already implemented, just enable)',
        'code_example': """
# Change from:
xi, ll = self._hamilton_filter(returns, covariates)

# To:
from inference.hamilton_filter import hamilton_filter_numba
xi, ll = hamilton_filter_numba(returns, covariates, ...)
        """
    })
```

**Medium Priority: Better Initialization**

```python
def _suggest_better_initialization(self):
    """Suggest improved parameter initialization."""
    n_iters = len(self.benchmark.iteration_timings)

    self.suggestions.append({
        'priority': 'MEDIUM',
        'component': 'EM Convergence',
        'issue': f'Required {n_iters} iterations (high)',
        'recommendation': 'Improve initial parameter estimates',
        'implementation': 'Initialize from classical HMM or use K-means for state means',
        'expected_speedup': '1.3-1.5x',
        'time_savings': 'Reduces iterations by 20-30%',
        'effort': 'Medium (requires implementation)'
    })
```

---

## CLI Interface

### Benchmark Script

**File**: `scripts/benchmark_training.py`

```python
"""
Performance benchmarking for TVTP-HMM training pipeline.

Usage:
    python scripts/benchmark_training.py [OPTIONS]

Examples:
    # Benchmark with real data
    python scripts/benchmark_training.py --start 2023-01-01 --end 2026-01-01

    # Quick benchmark with subset
    python scripts/benchmark_training.py --days 500

    # Compare different configurations
    python scripts/benchmark_training.py --max-iter 50
    python scripts/benchmark_training.py --max-iter 100

    # Verbose output with iteration details
    python scripts/benchmark_training.py --verbose
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from analysis.benchmark import PerformanceBenchmark, BenchmarkReport
from data.downloader import MarketDataDownloader
from data.feature_builder import FeatureBuilder
from models.tvtp_hmm import TVTPHMM
from config.settings import FEATURE_NAMES

def main():
    parser = argparse.ArgumentParser(
        description='Benchmark TVTP-HMM training performance'
    )
    parser.add_argument(
        '--start',
        default='2023-01-01',
        help='Training data start date (YYYY-MM-DD)'
    )
    parser.add_argument(
        '--end',
        help='Training data end date (default: today)'
    )
    parser.add_argument(
        '--days',
        type=int,
        help='Use last N days of data (alternative to start/end)'
    )
    parser.add_argument(
        '--max-iter',
        type=int,
        default=100,
        help='EM max iterations (default: 100)'
    )
    parser.add_argument(
        '--n-states',
        type=int,
        default=3,
        help='Number of HMM states (default: 3)'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Verbose output with iteration details'
    )

    args = parser.parse_args()

    print("[INFO] Starting TVTP-HMM performance benchmark")
    print()

    # Create benchmark instance
    benchmark = PerformanceBenchmark("TVTP-HMM Training Benchmark")

    with benchmark:
        # Download data
        print("[INFO] Downloading market data...")
        benchmark.start('data_download')
        downloader = MarketDataDownloader()
        raw_data = downloader.download_all(
            start_date=args.start,
            end_date=args.end
        )
        benchmark.stop('data_download')
        print(f"[INFO] Downloaded data: {len(raw_data)} symbols")

        # Build features
        print("[INFO] Building feature matrix...")
        benchmark.start('feature_building')
        feature_builder = FeatureBuilder()
        returns, covariates, dates = feature_builder.build(raw_data)
        benchmark.stop('feature_building')
        print(f"[INFO] Features built: {covariates.shape}")

        # Fit model
        print(f"[INFO] Fitting TVTP-HMM ({args.n_states} states, {args.max_iter} max iterations)...")
        benchmark.start('model_fitting')
        model = TVTPHMM(
            n_states=args.n_states,
            n_features=covariates.shape[1]
        )
        model.fit(
            returns,
            covariates,
            max_iter=args.max_iter,
            verbose=args.verbose,
            benchmark=benchmark  # Pass benchmark for instrumentation
        )
        benchmark.stop('model_fitting')
        print(f"[INFO] Model fitted: {model.n_iter_} iterations")
        print()

    # Print report
    report = BenchmarkReport(benchmark)
    report.print(verbose=args.verbose)

if __name__ == '__main__':
    main()
```

---

## Helper Utilities

### Formatting Functions

```python
# analysis/benchmark.py

def format_time(seconds: float) -> str:
    """
    Format seconds as human-readable time.

    Examples:
        45.2 -> "45.2s"
        135.7 -> "2m 15.7s"
        3825.0 -> "1h 3m"
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        mins = int(seconds // 60)
        secs = seconds % 60
        return f"{mins}m {secs:.1f}s"
    else:
        hours = int(seconds // 3600)
        mins = int((seconds % 3600) // 60)
        return f"{hours}h {mins}m"

def format_percentage(value: float, total: float) -> str:
    """Format as percentage with proper alignment."""
    pct = (value / total) * 100
    return f"{pct:6.1f}%"

def determine_status(pct: float) -> str:
    """
    Determine status marker based on percentage of total time.

    Returns:
        Status string: [BOTTLENECK], [SLOW], [WARN], or [OK]
    """
    if pct > 50:
        return "[BOTTLENECK]"
    elif pct > 25:
        return "[SLOW]"
    elif pct > 15:
        return "[WARN]"
    else:
        return "[OK]"
```

### Benchmark Comparison

```python
def compare_benchmarks(
    before: PerformanceBenchmark,
    after: PerformanceBenchmark
) -> str:
    """
    Compare two benchmarks to measure optimization impact.

    Useful for A/B testing optimizations:
    - Before: Python Hamilton filter
    - After: Numba Hamilton filter

    Args:
        before: Benchmark before optimization
        after: Benchmark after optimization

    Returns:
        Formatted comparison report
    """
    before_total = before.total_time()
    after_total = after.total_time()
    speedup = before_total / after_total
    time_saved = before_total - after_total

    report = f"""
BENCHMARK COMPARISON
====================
Before: {format_time(before_total)}
After:  {format_time(after_total)}
Speedup: {speedup:.2f}x
Time Saved: {format_time(time_saved)}

Component Improvements:
-----------------------
"""

    for component in before.timings:
        if component in after.timings:
            before_time = before.timings[component]
            after_time = after.timings[component]
            component_speedup = before_time / after_time
            component_saved = before_time - after_time

            report += f"  {component:30s} {component_speedup:4.2f}x  (saved {format_time(component_saved)})\n"

    return report
```

---

## Testing Strategy

### Unit Tests

**File**: `tests/test_benchmark.py`

```python
import time
import pytest
from analysis.benchmark import (
    PerformanceBenchmark,
    BenchmarkReport,
    OptimizationSuggestions,
    format_time,
    determine_status
)

def test_benchmark_context_manager():
    """Verify context manager properly tracks total time."""
    benchmark = PerformanceBenchmark()

    with benchmark:
        time.sleep(0.1)

    assert 0.09 < benchmark.total_time() < 0.15

def test_component_timing():
    """Verify component timing accumulates correctly."""
    benchmark = PerformanceBenchmark()

    benchmark.start('component_a')
    time.sleep(0.05)
    benchmark.stop('component_a')

    benchmark.start('component_a')  # Same component again
    time.sleep(0.05)
    benchmark.stop('component_a')

    # Should accumulate both calls
    assert 0.09 < benchmark.timings['component_a'] < 0.12

def test_nested_timing():
    """Verify nested component timing works correctly."""
    benchmark = PerformanceBenchmark()

    benchmark.start('outer')
    time.sleep(0.05)

    benchmark.start('inner')
    time.sleep(0.05)
    benchmark.stop('inner')

    time.sleep(0.05)
    benchmark.stop('outer')

    # Inner should be less than outer
    assert benchmark.timings['inner'] < benchmark.timings['outer']
    assert 0.04 < benchmark.timings['inner'] < 0.07
    assert 0.14 < benchmark.timings['outer'] < 0.18

def test_iteration_recording():
    """Verify iteration timing storage."""
    benchmark = PerformanceBenchmark()

    benchmark.record_iteration(0, {'e_step': 1.2, 'm_step': 0.8, 'll': -100.0})
    benchmark.record_iteration(1, {'e_step': 1.1, 'm_step': 0.7, 'll': -99.5})

    assert len(benchmark.iteration_timings) == 2
    assert benchmark.iteration_timings[0]['iteration'] == 0
    assert benchmark.iteration_timings[0]['e_step'] == 1.2
    assert benchmark.iteration_timings[1]['ll'] == -99.5

def test_optimization_suggestions_hamilton_filter():
    """Verify Hamilton filter bottleneck triggers Numba suggestion."""
    benchmark = PerformanceBenchmark()
    benchmark.timings = {
        'hamilton_filter': 300.0,
        'kim_smoother': 50.0,
        'other': 50.0
    }
    benchmark.start_time = 0
    benchmark.end_time = 400.0

    suggestions = OptimizationSuggestions(benchmark)

    # Should suggest Numba JIT (hamilton_filter is 75% of time)
    numba_suggestions = [s for s in suggestions.suggestions if 'Numba' in s['recommendation']]
    assert len(numba_suggestions) > 0
    assert numba_suggestions[0]['priority'] == 'HIGH'

def test_optimization_suggestions_slow_convergence():
    """Verify slow convergence triggers initialization suggestion."""
    benchmark = PerformanceBenchmark()
    benchmark.timings = {'model_fitting': 500.0}
    benchmark.iteration_timings = [{'iteration': i} for i in range(100)]  # 100 iterations
    benchmark.start_time = 0
    benchmark.end_time = 500.0

    suggestions = OptimizationSuggestions(benchmark)

    # Should suggest better initialization (>80 iterations)
    init_suggestions = [s for s in suggestions.suggestions if 'initialization' in s['recommendation'].lower()]
    assert len(init_suggestions) > 0

def test_report_generation():
    """Verify report generates without errors."""
    benchmark = PerformanceBenchmark()
    benchmark.timings = {
        'data_download': 10.0,
        'feature_building': 5.0,
        'model_fitting': 100.0,
        'hamilton_filter': 60.0,
        'kim_smoother': 20.0
    }
    benchmark.iteration_timings = [
        {'iteration': i, 'total': 2.0} for i in range(50)
    ]
    benchmark.start_time = 0
    benchmark.end_time = 115.0

    report = BenchmarkReport(benchmark)

    # Should not raise exception
    import io
    import sys
    old_stdout = sys.stdout
    sys.stdout = io.StringIO()

    report.print()
    output = sys.stdout.getvalue()

    sys.stdout = old_stdout

    assert 'PERFORMANCE BENCHMARK' in output
    assert 'data_download' in output
    assert 'hamilton_filter' in output

def test_format_time():
    """Test time formatting utility."""
    assert format_time(45.3) == "45.3s"
    assert format_time(135.7).startswith("2m")
    assert format_time(3825.0).startswith("1h")

def test_determine_status():
    """Test status determination logic."""
    assert determine_status(60.0) == "[BOTTLENECK]"
    assert determine_status(35.0) == "[SLOW]"
    assert determine_status(18.0) == "[WARN]"
    assert determine_status(10.0) == "[OK]"
```

---

## Pre-Production Checklist

- [ ] Verify timing overhead is <1% of total runtime
- [ ] Test with real data (756 observations, 3 states)
- [ ] Confirm nested timing works correctly
- [ ] Validate report formatting (80-column width, ASCII-safe)
- [ ] Test all optimization suggestion rules
- [ ] Verify status markers ([OK], [WARN], [SLOW], [BOTTLENECK])
- [ ] Test CLI script with various arguments
- [ ] Benchmark before/after Numba optimization
- [ ] Document expected performance targets
- [ ] Add comparison utility for measuring improvements
- [ ] Test with different max_iter values (50, 100, 200)
- [ ] Verify iteration trend analysis works correctly

---

## File Structure

```
HMM_NVO/
├── analysis/
│   ├── __init__.py
│   ├── feature_selection.py      # Existing (Phase 4.1)
│   ├── monte_carlo.py             # Phase 4.3
│   └── benchmark.py               # NEW: Performance benchmarking
├── scripts/
│   ├── run_feature_selection.py  # Existing
│   ├── run_monte_carlo.py         # Phase 4.3
│   └── benchmark_training.py      # NEW: Benchmark CLI
├── tests/
│   ├── test_feature_selection.py # Existing
│   ├── test_monte_carlo.py        # Phase 4.3
│   └── test_benchmark.py          # NEW: Benchmark tests
└── docs/
    └── plans/
        ├── 2026-01-04-production-pipeline-design.md
        ├── 2026-01-04-monte-carlo-design.md
        └── 2026-01-04-performance-benchmark-design.md  # This document
```

---

## Dependencies

**Existing Modules:**
- `models.tvtp_hmm.TVTPHMM` - Model to benchmark
- `data.downloader.MarketDataDownloader` - Data download component
- `data.feature_builder.FeatureBuilder` - Feature building component

**Standard Library Only:**
- `time.perf_counter()` - High-resolution timing
- `contextlib` - Context manager support (optional, can use __enter__/__exit__)

**No New Dependencies Required** ✓

---

## Expected Performance Improvements

### Baseline (Current)

- **Total time**: ~8-9 minutes (480-540 seconds)
- **Bottleneck**: Hamilton filter (Python implementation, ~55% of time)

### After Numba Optimization

- **Total time**: ~3-4 minutes (180-240 seconds)
- **Speedup**: 2.2-2.5x overall
- **Hamilton filter**: 3-5x faster (from 300s to 60-100s)
- **Target met**: ✓ Well under 10-minute requirement

### Additional Optimizations (If Needed)

- **Better initialization**: Reduces iterations by 20-30%
- **Vectorized transitions**: 1.5-2x faster M-step
- **Combined effect**: Potential 3-4x total speedup

---

## Future Enhancements (Out of Scope)

1. **Automated Regression Testing** - Run benchmarks on every commit, alert on slowdowns
2. **Comparison Database** - Store historical benchmarks, track trends over time
3. **Memory Profiling** - Add memory usage tracking alongside timing
4. **GPU Acceleration** - Benchmark JAX/PyTorch implementations if needed
5. **Detailed Flame Graphs** - Line-level profiling for deep dives
6. **Dashboard** - Web interface for visualizing benchmark history

---

## References

- [progress.md](../../progress.md) - Phase 4.4 requirements
- [HMM_Plan.md](../../HMM_Plan.md) - Performance targets (<10 min refit)
- [2026-01-04-production-pipeline-design.md](2026-01-04-production-pipeline-design.md) - Weekly refit pipeline
- Python `time` module documentation - High-resolution timing

---

**Design Status**: Complete
**Next Steps**: Implementation → Unit Tests → Benchmark Current Code → Apply Optimizations → Validate <10min Target
