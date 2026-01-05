"""
Unit tests for performance benchmarking (Phase 4.4).

Tests:
- PerformanceBenchmark: timing, context manager, nesting
- BenchmarkReport: formatting, suggestions
- OptimizationSuggestions: rule triggering

Author: TVTP-HMM Project
Date: 2026-01-04
"""

import pytest
import time
from analysis.benchmark import (
    PerformanceBenchmark,
    BenchmarkReport,
    OptimizationSuggestions
)


# ============================================================================
# PerformanceBenchmark Tests
# ============================================================================

class TestPerformanceBenchmark:
    """Tests for PerformanceBenchmark class."""

    def test_context_manager(self):
        """Test context manager records total time."""
        benchmark = PerformanceBenchmark("Test")

        with benchmark:
            time.sleep(0.01)

        total = benchmark.total_time()
        assert total >= 0.01
        assert total < 0.1  # Should be quick

    def test_component_timing(self):
        """Test component-level timing."""
        benchmark = PerformanceBenchmark()

        benchmark.start("component_a")
        time.sleep(0.01)
        benchmark.stop("component_a")

        benchmark.start("component_b")
        time.sleep(0.02)
        benchmark.stop("component_b")

        assert 'component_a' in benchmark.timings
        assert 'component_b' in benchmark.timings
        assert benchmark.timings['component_a'] >= 0.01
        assert benchmark.timings['component_b'] >= 0.02

    def test_accumulation(self):
        """Test timing accumulation for repeated components."""
        benchmark = PerformanceBenchmark()

        # Call same component twice
        benchmark.start("repeated")
        time.sleep(0.01)
        benchmark.stop("repeated")

        benchmark.start("repeated")
        time.sleep(0.01)
        benchmark.stop("repeated")

        # Should accumulate
        assert benchmark.timings['repeated'] >= 0.02

    def test_record_iteration(self):
        """Test iteration timing recording."""
        benchmark = PerformanceBenchmark()

        benchmark.record_iteration(0, {'e_step': 1.0, 'm_step': 0.5})
        benchmark.record_iteration(1, {'e_step': 0.9, 'm_step': 0.4})

        assert len(benchmark.iteration_timings) == 2
        assert benchmark.iteration_timings[0]['iteration'] == 0
        assert benchmark.iteration_timings[0]['e_step'] == 1.0


# ============================================================================
# OptimizationSuggestions Tests
# ============================================================================

class TestOptimizationSuggestions:
    """Tests for OptimizationSuggestions class."""

    def test_no_suggestions_fast_pipeline(self):
        """Fast pipeline should have no suggestions."""
        benchmark = PerformanceBenchmark()
        with benchmark:
            benchmark.start("model_fitting")
            time.sleep(0.01)
            benchmark.stop("model_fitting")

        suggestions = OptimizationSuggestions.analyze(benchmark)
        assert len(suggestions) == 0

    def test_slow_data_download_suggestion(self):
        """Slow data download triggers suggestion."""
        benchmark = PerformanceBenchmark()
        with benchmark:
            # Simulate slow download (35 seconds)
            benchmark.timings['data_download'] = 35.0
            time.sleep(0.001)

        suggestions = OptimizationSuggestions.analyze(benchmark)

        # Should suggest cache check
        cache_suggestions = [s for s in suggestions if 'cache' in s.suggestion.lower()]
        assert len(cache_suggestions) > 0

    def test_many_iterations_suggestion(self):
        """Many EM iterations triggers suggestion."""
        benchmark = PerformanceBenchmark()
        with benchmark:
            # Simulate 100 iterations
            for i in range(100):
                benchmark.record_iteration(i, {'e_step': 0.1, 'm_step': 0.05})
            time.sleep(0.001)

        suggestions = OptimizationSuggestions.analyze(benchmark)

        # Should suggest better initialization
        init_suggestions = [s for s in suggestions if 'initialization' in s.suggestion.lower()]
        assert len(init_suggestions) > 0

    def test_e_step_bottleneck_suggestion(self):
        """E-step bottleneck triggers high-priority suggestion."""
        benchmark = PerformanceBenchmark()
        with benchmark:
            benchmark.timings['model_fitting'] = 100.0
            benchmark.timings['e_step'] = 50.0  # 50% of model fitting
            time.sleep(0.001)

        suggestions = OptimizationSuggestions.analyze(benchmark)

        # Should suggest Numba for Hamilton filter
        high_priority = [s for s in suggestions if s.priority == 'HIGH']
        assert len(high_priority) > 0


# ============================================================================
# BenchmarkReport Tests
# ============================================================================

class TestBenchmarkReport:
    """Tests for BenchmarkReport class."""

    def test_to_dict_structure(self):
        """Test report dictionary structure."""
        benchmark = PerformanceBenchmark("Test Benchmark")
        with benchmark:
            benchmark.start("component_a")
            time.sleep(0.01)
            benchmark.stop("component_a")

        report = BenchmarkReport(benchmark)
        data = report.to_dict()

        assert 'name' in data
        assert 'total_time' in data
        assert 'timings' in data
        assert 'suggestions' in data
        assert data['name'] == "Test Benchmark"

    def test_print_no_crash(self):
        """Test print doesn't crash (output to stdout)."""
        benchmark = PerformanceBenchmark()
        with benchmark:
            benchmark.start("test")
            time.sleep(0.01)
            benchmark.stop("test")

        report = BenchmarkReport(benchmark)

        # Should not raise exception
        try:
            report.print()
        except Exception as e:
            pytest.fail(f"print() raised {e}")


# ============================================================================
# Integration Test
# ============================================================================

@pytest.mark.integration
class TestBenchmarkIntegration:
    """Integration test for benchmarking pipeline."""

    def test_full_benchmark_workflow(self):
        """Test complete benchmark workflow."""
        benchmark = PerformanceBenchmark("Integration Test")

        with benchmark:
            # Simulate data download
            benchmark.start("data_download")
            time.sleep(0.01)
            benchmark.stop("data_download")

            # Simulate feature building
            benchmark.start("feature_building")
            time.sleep(0.005)
            benchmark.stop("feature_building")

            # Simulate model fitting with iterations
            benchmark.start("model_fitting")

            for i in range(10):
                benchmark.start("e_step")
                time.sleep(0.002)
                benchmark.stop("e_step")

                benchmark.start("m_step")
                time.sleep(0.001)
                benchmark.stop("m_step")

                benchmark.record_iteration(i, {
                    'e_step': 0.002,
                    'm_step': 0.001,
                    'log_likelihood': -100.0 - i
                })

            benchmark.stop("model_fitting")

        # Generate report
        report = BenchmarkReport(benchmark)

        # Verify structure
        assert benchmark.total_time() > 0
        assert len(benchmark.timings) == 5  # data_download, feature_building, model_fitting, e_step, m_step
        assert len(benchmark.iteration_timings) == 10

        # Print report (visual check)
        report.print()

        # Export to dict
        data = report.to_dict()
        assert len(data['timings']) > 0
