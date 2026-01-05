# Phase 4 Design Summary - TVTP-HMM Production Components

**Date**: January 4, 2026
**Status**: All designs complete, ready for implementation

---

## Overview

Phase 4 completes the TVTP-HMM production system with three critical components:

1. **Production Pipeline (4.2)** - Automated weekly model refitting
2. **Monte Carlo Simulation (4.3)** - Forward-looking scenario generation
3. **Performance Benchmarking (4.4)** - Profiling and optimization

All designs are documented in detail in `docs/plans/` with complete specifications for implementation.

---

## Component Summary

### 4.2 Production Pipeline ✓

**Design Document**: [2026-01-04-production-pipeline-design.md](plans/2026-01-04-production-pipeline-design.md)

**Purpose**: Automate weekly TVTP-HMM refitting with graceful fallback handling

**Key Features**:
- Automated data download + feature building + model fitting
- Fallback to previous model on convergence failure (not classical HMM)
- Versioned model persistence (keeps last 12 weeks)
- Exit codes for automation (0=success, 1=hard failure, 2=fallback)
- Target execution time: <10 minutes

**Implementation Modules**:
- `pipelines/weekly_refit.py` - WeeklyRefitPipeline, ModelPersistence
- `scripts/run_weekly_refit.py` - CLI interface
- `tests/test_production_pipeline.py` - Unit tests

---

### 4.3 Monte Carlo Simulation ✓

**Design Document**: [2026-01-04-monte-carlo-design.md](plans/2026-01-04-monte-carlo-design.md)

**Purpose**: Generate forward-looking scenarios for risk management and stress testing

**Key Features**:
- Forward simulation with VAR(1) covariate forecasting
- Regime-aware risk metrics (VaR, CVaR, transition probabilities)
- 1000 scenarios in <5 seconds (Numba + parallel execution)
- Memory efficient (streams statistics, no full path storage)

**Implementation Modules**:
- `analysis/monte_carlo.py` - MonteCarloSimulator, CovariateModel, RiskMetrics
- `scripts/run_monte_carlo.py` - CLI interface
- `tests/test_monte_carlo.py` - Unit and integration tests

---

### 4.4 Performance Benchmarking ✓

**Design Document**: [2026-01-04-performance-benchmark-design.md](plans/2026-01-04-performance-benchmark-design.md)

**Purpose**: Profile training pipeline to identify bottlenecks and guide optimization

**Key Features**:
- Component-level timing (Hamilton filter, Kim smoother, M-step)
- Formatted text reports with optimization suggestions
- Rule-based recommendations (Numba, vectorization, etc.)
- Expected outcome: Identify Hamilton filter bottleneck, achieve 3-5x speedup

**Implementation Modules**:
- `analysis/benchmark.py` - PerformanceBenchmark, BenchmarkReport, OptimizationSuggestions
- `scripts/benchmark_training.py` - CLI interface
- `tests/test_benchmark.py` - Unit tests

---

## Key Design Decisions

### Decision 6: Weekly Refit Fallback Strategy

**Choice**: Use previous TVTP model on convergence failure (not classical HMM)

**Rationale**:
- Maintains TVTP capabilities rather than degrading to simpler model
- Simple logic: keep last successful model, log warning
- Retry fitting on next weekly run
- Only hard failure if no previous model exists

### Decision 7: Covariate Forecasting for Monte Carlo

**Choice**: VAR(1) autoregressive model for covariate evolution

**Rationale**:
- Captures cross-correlations between covariates (VIX vs sector)
- More realistic than fixed/constant assumptions
- Fast OLS estimation, no iterative optimization
- Alternative considered: Independent AR(1) per covariate (too simple, loses correlations)

### Decision 8: Performance Profiling Granularity

**Choice**: Component-level timing (not line-level profiling)

**Rationale**:
- Clear, actionable insights without overwhelming detail
- Focus on major operations: Hamilton filter, Kim smoother, M-step components
- Easier to interpret and act upon
- Line-level profiling (cProfile) available if needed for deep dives

---

## Expected Performance

### Production Pipeline
- **Baseline**: ~8-9 minutes (480-540s)
- **After Numba**: ~3-4 minutes (180-240s)
- **Speedup**: 2.2-2.5x overall
- **Target**: <10 minutes ✓ (well within requirement)

### Monte Carlo Simulation
- **Target**: 1000 scenarios in <5 seconds
- **Strategy**: Numba JIT + parallel execution (joblib)
- **Memory**: ~10 MB for 1000 scenarios (vs ~500 MB for full paths)

### Benchmarking Overhead
- **Target**: <1% of total runtime
- **Implementation**: High-resolution timing with `time.perf_counter()`

---

## Implementation Roadmap

### Phase 4.2: Production Pipeline (Week 1)
1. Implement `WeeklyRefitPipeline` class
2. Implement `ModelPersistence` class
3. Create CLI script with argument parsing
4. Write unit tests (ModelPersistence, pipeline workflow)
5. Integration test with real data
6. Validate fallback mechanism

### Phase 4.3: Monte Carlo Simulation (Week 2)
1. Implement `CovariateModel` (VAR fitting and simulation)
2. Implement `MonteCarloSimulator` core loop
3. Add Numba JIT compilation
4. Implement `RiskMetrics` calculations
5. Create CLI script
6. Write unit tests (each component)
7. Performance benchmark (verify <5s target)

### Phase 4.4: Performance Benchmarking (Week 3)
1. Implement `PerformanceBenchmark` class
2. Implement `OptimizationSuggestions` rules
3. Implement `BenchmarkReport` formatting
4. Integrate with TVTP-HMM `fit()` method
5. Create CLI script
6. Write unit tests
7. Run benchmark, apply Numba optimization
8. Validate <10 min target achieved

---

## Testing Strategy

### Unit Tests
- Component-level tests for each class
- Edge cases (convergence failure, no data, etc.)
- Reproducibility tests (random seed control)

### Integration Tests
- End-to-end pipeline with real market data
- Monte Carlo with fitted TVTP-HMM
- Benchmark full training run

### Performance Tests
- Weekly refit <10 minutes
- Monte Carlo 1000 scenarios <5 seconds
- Benchmark overhead <1% of runtime

---

## Dependencies

**No New Dependencies Required** ✓

All components use existing packages:
- numpy, scipy, pandas (data processing)
- numba (JIT compilation)
- joblib (parallel execution)
- Standard library (time, pickle, json, pathlib)

---

## Documentation

All designs include:
- Architecture overview
- Class structure and API
- Design decisions with rationale
- Example usage code
- CLI interface specification
- Testing strategy
- Expected performance metrics

**Design Documents**:
- [2026-01-04-production-pipeline-design.md](plans/2026-01-04-production-pipeline-design.md) (47 pages)
- [2026-01-04-monte-carlo-design.md](plans/2026-01-04-monte-carlo-design.md) (51 pages)
- [2026-01-04-performance-benchmark-design.md](plans/2026-01-04-performance-benchmark-design.md) (43 pages)

**Total**: 141 pages of detailed design documentation

---

## Next Steps

1. **Review designs** - Validate approach and trade-offs
2. **Prioritize implementation** - Production pipeline (4.2) → Benchmarking (4.4) → Monte Carlo (4.3)
3. **Implement components** - Follow design documents
4. **Test thoroughly** - Unit + integration + performance tests
5. **Optimize** - Use benchmarking to achieve <10 min target
6. **Deploy** - Set up cron jobs for weekly automation

---

## Success Criteria

- [x] All Phase 4 components designed
- [x] Design documents written and reviewed
- [x] Key decisions documented
- [x] No new dependencies required
- [ ] Implementation complete
- [ ] All tests passing
- [ ] Performance targets met (<10 min refit, <5s Monte Carlo)
- [ ] Production deployment ready

---

**Status**: Design phase complete ✓
**Next**: Implementation phase
