"""
Performance benchmarking for TVTP-HMM training pipeline.

This module provides:
- PerformanceBenchmark: Component-level timing with context manager
- BenchmarkReport: Formatted text reports
- OptimizationSuggestions: Rule-based recommendations

Design:
- Component-level timing (not line-level profiling)
- <1% profiling overhead
- Actionable optimization suggestions
- ASCII-safe text output

Author: TVTP-HMM Project
Date: 2026-01-04
"""

import logging
import time
from typing import Dict, List, Optional, Any
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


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
        self.timings = {}  # {component_name: duration_seconds}
        self.iteration_timings = []  # Per-EM-iteration breakdown
        self.active_timers = {}  # Stack for nested timing
        self.start_time = None
        self.end_time = None

    def start(self, component: str):
        """
        Start timing a component.

        Args:
            component: Component identifier (e.g., 'data_download', 'e_step')
        """
        self.active_timers[component] = time.perf_counter()

    def stop(self, component: str):
        """
        Stop timing and record duration.

        Accumulates time if component called multiple times.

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
            breakdown: Dictionary with per-component times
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
        """Total elapsed time for benchmark in seconds."""
        if self.start_time is None or self.end_time is None:
            return 0.0
        return self.end_time - self.start_time


@dataclass
class OptimizationSuggestion:
    """Single optimization recommendation."""
    priority: str  # HIGH, MEDIUM, LOW
    condition: str  # What triggered this suggestion
    suggestion: str  # What to do
    expected_speedup: str  # Expected improvement


class OptimizationSuggestions:
    """Rule-based optimization recommendations."""

    @staticmethod
    def analyze(benchmark: PerformanceBenchmark) -> List[OptimizationSuggestion]:
        """
        Analyze benchmark results and generate suggestions.

        Args:
            benchmark: Completed benchmark run

        Returns:
            List of optimization suggestions
        """
        suggestions = []
        total = benchmark.total_time()

        if total == 0:
            return suggestions

        timings = benchmark.timings

        # Rule 1: Data download too slow
        if timings.get('data_download', 0) > 30:
            suggestions.append(OptimizationSuggestion(
                priority='LOW',
                condition=f"Data download took {timings['data_download']:.1f}s (>30s)",
                suggestion="Check SQLite cache configuration. Verify cache hits.",
                expected_speedup="Variable (depends on cache)"
            ))

        # Rule 2: EM iterations excessive
        n_iterations = len(benchmark.iteration_timings)
        if n_iterations > 80:
            suggestions.append(OptimizationSuggestion(
                priority='MEDIUM',
                condition=f"{n_iterations} EM iterations (>80)",
                suggestion="Improve initialization (use k-means for starting values)",
                expected_speedup="1.3-1.5x"
            ))

        # Rule 3: Model fitting dominates (expected, but check breakdown)
        model_fit_time = timings.get('model_fitting', 0)
        if model_fit_time > 0.4 * total:
            # Check if E-step is bottleneck
            e_step_time = timings.get('e_step', 0)
            if e_step_time > 0.4 * model_fit_time:
                suggestions.append(OptimizationSuggestion(
                    priority='HIGH',
                    condition=f"E-step takes {e_step_time/model_fit_time*100:.1f}% of model fitting",
                    suggestion="Enable Numba JIT compilation for Hamilton filter",
                    expected_speedup="3-5x on E-step"
                ))

            # Check if M-step is bottleneck
            m_step_time = timings.get('m_step', 0)
            if m_step_time > 0.15 * model_fit_time:
                suggestions.append(OptimizationSuggestion(
                    priority='MEDIUM',
                    condition=f"M-step takes {m_step_time/model_fit_time*100:.1f}% of model fitting",
                    suggestion="Vectorize transition weight gradient computation",
                    expected_speedup="1.5-2x on M-step"
                ))

        return suggestions


class BenchmarkReport:
    """Formatted text report generator for benchmark results."""

    def __init__(self, benchmark: PerformanceBenchmark):
        """
        Initialize report generator.

        Args:
            benchmark: Completed benchmark run
        """
        self.benchmark = benchmark

    def print(self):
        """Print formatted report to console."""
        print("\n" + "="*70)
        print(f"PERFORMANCE BENCHMARK: {self.benchmark.name}")
        print("="*70)

        # Total time
        total = self.benchmark.total_time()
        print(f"\nTotal Time: {total:.2f}s ({total/60:.2f} minutes)")

        # Component breakdown
        print("\n" + "-"*70)
        print("COMPONENT TIMING BREAKDOWN")
        print("-"*70)

        timings = self.benchmark.timings
        if timings:
            # Sort by time
            sorted_components = sorted(timings.items(), key=lambda x: x[1], reverse=True)

            for component, duration in sorted_components:
                percent = (duration / total * 100) if total > 0 else 0
                status = self._get_status_marker(component, percent)
                print(f"  {component:30s}  {duration:8.2f}s  ({percent:5.1f}%)  {status}")
        else:
            print("  No timing data recorded")

        # Iteration details
        if self.benchmark.iteration_timings:
            print("\n" + "-"*70)
            print("EM ITERATION DETAILS")
            print("-"*70)

            n_iter = len(self.benchmark.iteration_timings)
            print(f"  Total Iterations: {n_iter}")

            if n_iter > 0:
                # Average iteration time
                avg_iter_time = total / n_iter if 'model_fitting' in timings else 0
                print(f"  Avg Iteration Time: {avg_iter_time:.3f}s")

                # First vs last iteration (convergence speed)
                if n_iter >= 2:
                    first_iter = self.benchmark.iteration_timings[0]
                    last_iter = self.benchmark.iteration_timings[-1]
                    print(f"  First Iteration: {sum(v for k,v in first_iter.items() if k != 'iteration'):.3f}s")
                    print(f"  Last Iteration:  {sum(v for k,v in last_iter.items() if k != 'iteration'):.3f}s")

        # Optimization suggestions
        suggestions = OptimizationSuggestions.analyze(self.benchmark)

        if suggestions:
            print("\n" + "-"*70)
            print("OPTIMIZATION SUGGESTIONS")
            print("-"*70)

            for i, sug in enumerate(suggestions, 1):
                print(f"\n  [{sug.priority}] Suggestion {i}:")
                print(f"    Condition: {sug.condition}")
                print(f"    Action:    {sug.suggestion}")
                print(f"    Speedup:   {sug.expected_speedup}")

        # Performance target check
        print("\n" + "-"*70)
        print("PERFORMANCE TARGET CHECK")
        print("-"*70)

        target_seconds = 600  # 10 minutes
        if total < target_seconds:
            print(f"  [SUCCESS] Target met: {total:.1f}s < {target_seconds}s (10 min)")
        else:
            print(f"  [WARN] Target missed: {total:.1f}s > {target_seconds}s (10 min)")
            print(f"  Need to reduce by: {total - target_seconds:.1f}s")

        print("\n" + "="*70 + "\n")

    def _get_status_marker(self, component: str, percent: float) -> str:
        """
        Get status marker based on component and percentage.

        Args:
            component: Component name
            percent: Percentage of total time

        Returns:
            Status marker string
        """
        # Hamilton filter expected to be slow (but can optimize with Numba)
        if 'hamilton_filter' in component or 'e_step' in component:
            if percent > 40:
                return "[BOTTLENECK]"
            return ""

        # Data download should be fast (cached)
        if 'data_download' in component:
            if percent > 10:
                return "[SLOW]"
            return ""

        # Transition updates
        if 'transition' in component or 'm_step' in component:
            if percent > 15:
                return "[BOTTLENECK]"
            return ""

        return ""

    def to_dict(self) -> Dict[str, Any]:
        """Export benchmark data as dictionary."""
        return {
            'name': self.benchmark.name,
            'total_time': self.benchmark.total_time(),
            'timings': self.benchmark.timings.copy(),
            'iteration_timings': self.benchmark.iteration_timings.copy(),
            'suggestions': [
                {
                    'priority': s.priority,
                    'condition': s.condition,
                    'suggestion': s.suggestion,
                    'expected_speedup': s.expected_speedup
                }
                for s in OptimizationSuggestions.analyze(self.benchmark)
            ]
        }
