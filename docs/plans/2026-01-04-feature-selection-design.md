# Feature Selection Module Design

**Date**: 2026-01-04
**Phase**: 4.1 - Production Pipelines & Feature Selection
**Status**: Design Approved

---

## Overview

This document specifies the design for a greedy forward feature selection module optimized for TVTP-HMM models. The module will identify which subset of the 6 engineered covariates maximally improves regime transition prediction accuracy.

**Goal**: Automatically select features that improve transition prediction AUC while avoiding overfitting and handling convergence failures gracefully.

---

## Design Decisions

### 1. Selection Algorithm: Hybrid Greedy Forward Selection

**Approach**: Greedy forward selection with walk-forward cross-validation for robustness

**Rationale**:
- Greedy forward: Computationally feasible with 6 features (vs exhaustive search with 2^6 = 64 combinations)
- Hybrid CV: Single 60/20/20 split for speed, but 3-5 fold walk-forward validation for each candidate to ensure stability
- Balances speed (important for slow TVTP-HMM fitting) with robustness (prevents overfitting to specific time periods)

### 2. Evaluation Criterion: Average Transition AUC

**Metric**: Mean AUC across all transition pairs (i→j), averaged across all CV folds

**Calculation**:
1. For each CV fold, compute transition AUCs using `HMMMetrics.transition_prediction_metrics`
2. Average all valid transition AUCs (Bull→Bear, Bull→Neutral, etc.) within that fold
3. Average across all CV folds to get final score

**Rationale**:
- Treats all transitions equally (user-selected option A)
- Directly measures what TVTP-HMM is designed for: predicting regime transitions
- More interpretable than overall log-likelihood

### 3. Stopping Criterion: Minimum Improvement Threshold

**Rule**: Stop when adding the next best feature improves average AUC by less than 0.005 (0.5%)

**Rationale**:
- Prevents adding marginally useful features that may overfit
- Threshold of 0.005 is meaningful (half a percentage point) but not overly conservative
- User-adjustable parameter for experimentation

### 4. Convergence Failure Handling: Penalty-Based

**Strategy**:
- Track convergence failures per feature subset across CV folds
- If >50% of folds fail to converge, assign penalty AUC of 0.45 (below random)
- Log all failures with feature subset details for debugging
- Use reduced `max_iter=50` during feature selection for speed

**Rationale**:
- Gracefully handles TVTP-HMM convergence issues without crashing
- Penalty approach allows occasional failures without disqualifying useful features
- Faster iterations during selection (quality refinement happens in final model)

---

## Architecture

### Core Components

```
analysis/
└── feature_selection.py
    ├── FeatureSelector              # Main selection class
    ├── FeatureSelectionResult       # Output dataclass
    └── Helper functions
```

### FeatureSelector Class

**Main Methods**:

1. **`fit(returns, covariates, dates, feature_names, model_class=TVTPHMM, **kwargs)`**
   - Performs 60/20/20 data split (initial_train / selection_validation / final_test)
   - Runs greedy selection loop on first 80%
   - Validates final feature set on held-out 20%
   - Returns `FeatureSelectionResult` object

2. **`_evaluate_feature_subset(feature_indices, returns, covariates, n_folds=5)`**
   - Slices covariate matrix to include only specified features
   - Runs `RollingWindowBacktester` with n_folds
   - Computes average transition AUC across folds
   - Returns `(mean_auc, std_auc, convergence_failure_rate)`

3. **`_compute_transition_auc(y_true, trans_probs)`**
   - Extracts all transition AUCs from model predictions
   - Averages across all valid transition pairs
   - Returns scalar AUC score

**Configuration Parameters**:
- `improvement_threshold`: Minimum AUC improvement to continue (default: 0.005)
- `n_cv_folds`: Number of walk-forward CV folds (default: 5)
- `max_iter`: EM iterations during selection (default: 50)
- `convergence_failure_penalty`: AUC assigned to failed subsets (default: 0.45)
- `convergence_failure_threshold`: Failure rate to trigger penalty (default: 0.5)

### FeatureSelectionResult Dataclass

```python
@dataclass
class FeatureSelectionResult:
    selected_features: List[str]           # Feature names in selection order
    selected_indices: List[int]            # Feature indices
    performance_history: List[Dict]        # Per-iteration metrics
    final_auc: float                       # Best AUC achieved
    feature_rankings: pd.DataFrame         # All features ranked by importance
    convergence_stats: Dict                # Convergence failure statistics
    test_set_performance: Dict             # Final held-out test metrics
```

**Utility Methods**:
- `plot_selection_history()`: Matplotlib lineplot of AUC vs features added
- `get_feature_importance()`: DataFrame with features ranked by contribution
- `fit_final_model()`: Refit TVTP-HMM on full train data with selected features

---

## Algorithm Flow

### Greedy Forward Selection

```
1. Split data: 60% initial_train, 20% selection_validation, 20% final_test
2. Initialize:
   - selected_features = []
   - remaining_features = [0, 1, 2, 3, 4, 5]
   - best_auc = 0.0

3. While remaining_features is not empty:
   a. For each candidate in remaining_features:
      - Create test_subset = selected_features + [candidate]
      - Slice covariates to include only test_subset columns
      - Run 5-fold walk-forward CV on initial_train + selection_validation
      - Compute mean_auc, std_auc, failure_rate

   b. Select best_candidate = argmax(mean_auc)

   c. Check stopping criterion:
      - improvement = best_candidate_auc - best_auc
      - if improvement < 0.005: break

   d. Add best_candidate to selected_features
      - Remove from remaining_features
      - Update best_auc
      - Log iteration results

4. Final validation:
   - Refit model with selected_features on full 80% training data
   - Evaluate on held-out 20% test set
   - Store test set metrics

5. Return FeatureSelectionResult
```

### Convergence Failure Handling

For each feature subset evaluation:
```
1. Track convergence failures across CV folds
2. failure_rate = n_failures / n_folds
3. If failure_rate > 0.5:
   - mean_auc = 0.45  # Penalty
   - Log warning with feature subset details
4. Else:
   - mean_auc = average of successful folds only
```

---

## Integration Points

### Leverages Existing Code

1. **`RollingWindowBacktester`** (`evaluation/backtester.py`)
   - Used directly for walk-forward CV
   - No reimplementation needed

2. **`HMMMetrics.transition_prediction_metrics`** (`evaluation/metrics.py`)
   - Used to compute transition AUCs
   - Returns dict with AUC scores for each transition pair

3. **`TVTPHMM`** (`models/tvtp_hmm.py`)
   - Model class passed as parameter to `FeatureSelector`
   - Allows testing with different models (e.g., baseline HMM)

### New Dependencies

- None (uses only existing modules)

---

## Output Artifacts

### 1. Feature Selection Results

Saved to: `saved_models/feature_selection/selection_results_YYYY-MM-DD.pkl`

Contains full `FeatureSelectionResult` object for analysis.

### 2. Selection Report

Saved to: `saved_models/feature_selection/selection_report_YYYY-MM-DD.txt`

Human-readable report with:
- Selected features in order
- Performance history (AUC per iteration)
- Convergence statistics
- Test set performance
- Recommended model configuration

### 3. Visualization

Saved to: `saved_models/feature_selection/selection_history_YYYY-MM-DD.png`

Line plot showing:
- X-axis: Number of features selected
- Y-axis: Average transition AUC
- Error bars: Standard deviation across CV folds
- Markers: Convergence failure rate

---

## Usage Example

```python
from data.downloader import MarketDataDownloader
from data.feature_builder import FeatureBuilder
from analysis.feature_selection import FeatureSelector
from models.tvtp_hmm import TVTPHMM
from config.settings import FEATURE_NAMES

# Download data and build features
downloader = MarketDataDownloader()
raw_data = downloader.download_all()
builder = FeatureBuilder()
returns, covariates, dates = builder.build_features(raw_data)

# Run feature selection
selector = FeatureSelector(
    improvement_threshold=0.005,
    n_cv_folds=5,
    max_iter=50
)

result = selector.fit(
    returns=returns,
    covariates=covariates,
    dates=dates,
    feature_names=FEATURE_NAMES,
    model_class=TVTPHMM,
    n_states=3
)

# Analyze results
print(f"Selected features: {result.selected_features}")
print(f"Final AUC: {result.final_auc:.4f}")
print(f"Test set AUC: {result.test_set_performance['avg_transition_auc']:.4f}")

result.plot_selection_history()
print(result.get_feature_importance())

# Fit final production model with selected features only
final_model = result.fit_final_model(
    returns=returns,
    covariates=covariates,
    feature_indices=result.selected_indices,
    max_iter=100  # Full EM iterations for production
)
```

---

## Performance Expectations

### Computational Cost

With 6 features and 5-fold CV:
- Worst case: 6 + 5 + 4 + 3 + 2 + 1 = 21 feature subset evaluations
- Each evaluation: 5 CV folds × ~30 seconds/fold = 150 seconds
- Total: ~53 minutes (worst case, all features selected)

**Optimizations**:
- Reduced `max_iter=50` during selection (vs 100 for production)
- Numba-accelerated Hamilton filter (already implemented)
- Early stopping when improvement < threshold

### Expected Outcome

Based on domain knowledge from [HMM_Plan.md](HMM_Plan.md) section 4.3:
- Likely 3-4 features will be selected
- Expected features: `vix_zscore`, `xlv_momentum_20d`, `nvo_vs_xlv`, `volume_ratio`
- Test set AUC improvement: 5-10% over full 6-feature model (reduced overfitting)

---

## Testing Strategy

### Unit Tests

1. **Data splitting**: Verify 60/20/20 split correctness
2. **Feature indexing**: Ensure covariate slicing works correctly
3. **AUC computation**: Validate against known synthetic data
4. **Convergence handling**: Test penalty application for failed models

### Integration Tests

1. **End-to-end selection**: Run on synthetic TVTP data with known ground truth
2. **Backtest integration**: Verify `RollingWindowBacktester` compatibility
3. **Result serialization**: Test saving/loading of results

### Validation Tests

1. **Real data selection**: Run on full NVO dataset, verify sensible features chosen
2. **Stability test**: Run multiple times with different random seeds, check consistency
3. **Performance test**: Verify selection completes in <60 minutes

---

## Future Enhancements

### Phase 4+ Improvements

1. **Recursive Feature Elimination**: Add backward elimination option
2. **Statistical Significance**: Add permutation test for feature importance
3. **Multi-objective**: Optimize for AUC + Sharpe ratio jointly
4. **Parallelization**: Parallelize candidate feature evaluation across cores
5. **Regularization Path**: Add L1 regularization as alternative to greedy selection

---

## References

- Section 4.3 of [HMM_Plan.md](../HMM_Plan.md): Original feature selection specification
- [progress.md](../../progress.md): Phase 4 objectives
- Guyon & Elisseeff (2003): "An Introduction to Variable and Feature Selection"
- Kohavi & John (1997): "Wrappers for feature subset selection"

---

**Document Status**: Design approved, ready for implementation
**Next Step**: Create detailed implementation plan using `superpowers:writing-plans` skill
