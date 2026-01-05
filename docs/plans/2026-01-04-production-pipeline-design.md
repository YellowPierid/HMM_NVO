# Production Pipeline Design - Weekly TVTP-HMM Refit

**Date**: 2026-01-04
**Phase**: 4.2
**Status**: Design Complete

---

## Overview

This document specifies the design for an automated production pipeline that performs weekly TVTP-HMM model refitting with graceful fallback handling. The pipeline downloads fresh market data, builds features using pre-selected covariates, fits the TVTP-HMM model, and persists versioned artifacts.

**Key Requirements:**
- Automated weekly execution via cron/scheduler
- Fallback to previous model on convergence failure
- Versioned model persistence with metadata
- Target execution time: <10 minutes
- ASCII-safe logging (no emojis)

---

## Architecture Overview

### Core Components

1. **WeeklyRefitPipeline** - Main orchestrator class
2. **ModelPersistence** - Versioned artifact management
3. **RefitConfig** - Configuration dataclass

### High-Level Workflow

```
Download Data → Build Features → Load Feature Config → Fit TVTP-HMM
                                                            ↓
                                              ┌─────────────┴─────────────┐
                                              ↓                           ↓
                                         Success                      Failure
                                              ↓                           ↓
                                      Save New Model           Load Previous Model
                                              ↓                     + Log Warning
                                              ↓                           ↓
                                              └───────────┬───────────────┘
                                                          ↓
                                              Return Model + Metadata
```

### Design Principles

- **Stateless execution**: Each run is independent
- **Fail-safe defaults**: Hard failure if no fallback available
- **Comprehensive logging**: Every step logged with text-based markers
- **Time budget**: Configurable `max_iter` to meet <10 min target

---

## Configuration

### RefitConfig Dataclass

```python
@dataclass
class RefitConfig:
    """Configuration for weekly refit pipeline."""

    # Data parameters
    training_window_days: int = 756      # 3 years of trading days
    lookback_buffer_days: int = 60       # Extra days for feature warmup

    # Model parameters
    n_states: int = 3                    # Bull/Neutral/Bear
    max_iter: int = 100                  # EM iterations
    em_tolerance: float = 1e-6
    random_state: int = 42

    # Feature configuration
    feature_config_path: str = 'saved_models/feature_selection/selection_results_latest.pkl'

    # Persistence
    models_dir: str = 'saved_models/production'
    keep_n_versions: int = 12            # Keep last 3 months (weekly)
```

### Model Metadata Structure

```python
{
    'fit_date': '2026-01-04',
    'training_period': {
        'start': '2023-01-05',
        'end': '2026-01-03'
    },
    'n_observations': 756,
    'feature_names': ['vix_zscore', 'xlv_momentum_20d', 'nvo_vs_xlv', ...],
    'convergence': {
        'converged': True,
        'n_iterations': 47,
        'final_log_likelihood': -123.45,
        'aic': 256.90,
        'bic': 289.12
    },
    'fit_time_seconds': 142.7,
    'fallback_used': False
}
```

---

## WeeklyRefitPipeline Implementation

### Class Structure

```python
class WeeklyRefitPipeline:
    """
    Production pipeline for weekly TVTP-HMM refitting.

    Workflow:
    1. Download fresh market data
    2. Build feature matrix using pre-selected features
    3. Fit TVTP-HMM model
    4. On success: Save new model + metadata
    5. On failure: Load previous model, log warning
    """

    def __init__(self, config: RefitConfig):
        self.config = config
        self.downloader = MarketDataDownloader()
        self.feature_builder = FeatureBuilder()
        self.persistence = ModelPersistence(config.models_dir)

    def run(self) -> Dict[str, Any]:
        """
        Execute weekly refit pipeline.

        Returns:
            {
                'model': TVTPHMM,
                'metadata': dict,
                'success': bool,
                'fallback_used': bool
            }
        """
```

### Core Methods

#### 1. `_download_data()`

```python
def _download_data(self) -> Dict[str, pd.DataFrame]:
    """
    Download latest market data with retry logic.

    Uses existing MarketDataDownloader with:
    - Exponential backoff (3 retries)
    - SQLite caching with staleness checks
    - Validation (price jumps, volume, duplicates)

    Returns:
        Dictionary of {symbol: DataFrame}

    Raises:
        RuntimeError: If download fails after retries
    """
```

#### 2. `_prepare_training_data()`

```python
def _prepare_training_data(
    self,
    raw_data: Dict[str, pd.DataFrame]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    Load feature config and build training data.

    Steps:
    1. Load feature selection results from disk
    2. Extract selected feature names
    3. Build feature matrix using FeatureBuilder
    4. Validate data quality (no NaN, correct shapes)

    Returns:
        (returns, covariates, dates, feature_names)
    """
```

#### 3. `_fit_model()`

```python
def _fit_model(
    self,
    returns: np.ndarray,
    covariates: np.ndarray
) -> Tuple[TVTPHMM, Dict]:
    """
    Fit TVTP-HMM with convergence monitoring.

    Steps:
    1. Initialize TVTPHMM with config parameters
    2. Fit using EM algorithm (max_iter, tol from config)
    3. Validate fitted model (sanity checks)
    4. Build metadata dictionary

    Returns:
        (fitted_model, metadata)

    Raises:
        RuntimeError: If fitting fails or produces invalid model
    """
```

#### 4. `_handle_fit_failure()`

```python
def _handle_fit_failure(self, error: Exception) -> Tuple[TVTPHMM, Dict]:
    """
    Load most recent successful model on failure.

    Steps:
    1. Log detailed warning with failure reason
    2. Load latest model using ModelPersistence
    3. Update metadata to indicate fallback usage
    4. Return previous model

    Returns:
        (previous_model, updated_metadata)

    Raises:
        RuntimeError: If no previous model exists
    """
```

#### 5. `_save_model()`

```python
def _save_model(self, model: TVTPHMM, metadata: Dict) -> str:
    """
    Persist model + metadata with versioned filename.

    Steps:
    1. Save using ModelPersistence.save()
    2. Cleanup old versions (keep config.keep_n_versions)
    3. Log saved paths

    Returns:
        Path to saved model file
    """
```

#### 6. `_validate_model()`

```python
def _validate_model(self, model: TVTPHMM) -> bool:
    """
    Sanity checks on fitted model parameters.

    Checks:
    - Emission variances > 0
    - Transition probabilities in [0, 1]
    - Transition rows sum to 1.0
    - No NaN/Inf in parameters
    - Mean ordering preserved (if constrained)

    Returns:
        True if valid

    Raises:
        ValueError: If validation fails
    """
```

---

## Error Handling & Fallback Logic

### Failure Scenarios

| Scenario | Detection | Response | Exit Code |
|----------|-----------|----------|-----------|
| EM fails to converge | `max_iter` reached | Load previous model, log warning | 2 |
| Numerical instability | NaN/Inf in parameters | Load previous model, log warning | 2 |
| Data download failure | MarketDataDownloader exception | Re-raise (hard failure) | 1 |
| No previous model | First run + fit failure | Raise RuntimeError | 1 |
| Feature config missing | File not found | Raise RuntimeError | 1 |

### Logging Strategy

```python
# Success case
logger.info("[SUCCESS] Model fitted successfully in {fit_time:.1f}s")
logger.info("[INFO] Convergence: {n_iter} iterations, LL={ll:.4f}")

# Failure with fallback
logger.warning("[WARN] Model fitting failed: {error_reason}")
logger.warning("[WARN] Using previous model from {previous_date}")
logger.info("[INFO] Loaded fallback model: {model_path}")

# Hard failure
logger.error("[ERROR] Cannot proceed: {reason}")
raise RuntimeError(f"Pipeline failed: {reason}")
```

---

## ModelPersistence Implementation

### Class Structure

```python
class ModelPersistence:
    """Handles saving/loading versioned TVTP-HMM models."""

    def __init__(self, models_dir: str):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def save(self, model: TVTPHMM, metadata: Dict) -> str:
        """
        Save model with versioned filename.

        Uses atomic write:
        1. Write to .tmp file
        2. Rename to final filename

        Returns:
            Path to saved model file
        """

    def load_latest(self) -> Tuple[TVTPHMM, Dict]:
        """
        Load most recent successful model.

        Finds newest by parsing date from filename.

        Returns:
            (model, metadata)

        Raises:
            FileNotFoundError: If no models exist
        """

    def cleanup_old_versions(self, keep_n: int):
        """
        Remove models older than keep_n versions.

        Deletes both .pkl and .json files together.
        """

    def list_versions(self) -> List[Tuple[str, datetime]]:
        """
        List all available model versions.

        Returns:
            List of (filename, fit_date) tuples, sorted newest first
        """
```

### Filename Convention

- Models: `tvtp_hmm_YYYYMMDD.pkl` (e.g., `tvtp_hmm_20260104.pkl`)
- Metadata: `metadata_YYYYMMDD.json` (matching date)

### Atomic Save Strategy

1. Write to temporary file: `tvtp_hmm_YYYYMMDD.pkl.tmp`
2. After successful write: `os.rename()` to final filename
3. Prevents corruption if save interrupted

### Version Cleanup

- Runs after successful save
- Keeps `keep_n` most recent models (default: 12 = 3 months weekly)
- Deletes both `.pkl` and `.json` files together
- Sorts by date extracted from filename

---

## CLI Interface

### Command-Line Script

**File**: `scripts/run_weekly_refit.py`

```python
"""
Weekly TVTP-HMM refit script for production use.

Usage:
    python scripts/run_weekly_refit.py [--config CONFIG_PATH] [--verbose]

Examples:
    # Standard weekly run
    python scripts/run_weekly_refit.py

    # Custom configuration
    python scripts/run_weekly_refit.py --config my_config.yaml

    # Verbose logging
    python scripts/run_weekly_refit.py --verbose
"""
```

### Exit Codes

- `0`: Model fitted successfully
- `1`: Hard failure (no data, no previous model, critical error)
- `2`: Fallback used (convergence failure, loaded previous model)

### Example Output

```
[INFO] Starting weekly refit pipeline - 2026-01-04
[INFO] Downloading data for symbols: NVO, ^VIX, XLV, LLY, ^GSPC
[INFO] Building features using 6 pre-selected covariates
[INFO] Training TVTP-HMM (3 states, 756 observations)
[SUCCESS] Model fitted successfully in 147.2s
[INFO] Convergence: 52 iterations, LL=-1234.56
[INFO] Saved model: saved_models/production/tvtp_hmm_20260104.pkl
[INFO] Cleaned up 1 old model version(s)
```

### Automation Integration

```bash
# Cron job - Run every Sunday at 6 AM
0 6 * * 0 cd /path/to/HMM_NVO && python scripts/run_weekly_refit.py >> logs/refit.log 2>&1

# Check exit code in automation script
if [ $? -eq 2 ]; then
    echo "Warning: Fallback model used"
fi
```

---

## Testing Strategy

### Unit Tests

**File**: `tests/test_production_pipeline.py`

#### ModelPersistence Tests

```python
def test_save_and_load_model():
    """Test round-trip serialization."""

def test_load_latest_picks_newest():
    """Verify correct version selection from multiple models."""

def test_cleanup_removes_old_versions():
    """Verify version management keeps correct count."""

def test_atomic_save_with_interruption():
    """Simulate interruption during save, verify no corruption."""
```

#### WeeklyRefitPipeline Tests

```python
def test_successful_refit_saves_model():
    """Happy path - fit succeeds, model saved."""

def test_convergence_failure_loads_previous():
    """Fallback logic - fit fails, previous model loaded."""

def test_no_previous_model_raises_error():
    """First-run failure - no fallback available."""

def test_data_download_failure_propagates():
    """Hard failure - data unavailable."""

def test_model_validation_rejects_invalid():
    """Sanity checks reject malformed models."""

def test_feature_config_missing_raises_error():
    """Missing feature selection results."""
```

### Integration Test

```python
def test_full_pipeline_with_real_data():
    """
    End-to-end test with real market data.

    Steps:
    1. Run pipeline with fresh data download
    2. Verify model saved with correct metadata
    3. Simulate convergence failure on second run
    4. Verify fallback to first model
    5. Check exit codes match expected values
    6. Validate cleanup removed old versions
    """
```

### Pre-Production Validation Checklist

- [ ] Run on historical data (multiple weeks)
- [ ] Verify fit time < 10 minutes target
- [ ] Test fallback mechanism with forced failure
- [ ] Verify cleanup maintains correct version count
- [ ] Check log output is ASCII-safe (no emojis)
- [ ] Validate metadata JSON structure
- [ ] Test with missing feature config file
- [ ] Verify atomic save prevents corruption
- [ ] Test cron job integration
- [ ] Monitor memory usage during fit

---

## File Structure

```
HMM_NVO/
├── pipelines/
│   ├── __init__.py
│   └── weekly_refit.py          # WeeklyRefitPipeline + ModelPersistence
├── scripts/
│   └── run_weekly_refit.py      # CLI interface
├── tests/
│   └── test_production_pipeline.py
├── saved_models/
│   └── production/
│       ├── tvtp_hmm_20260104.pkl
│       ├── metadata_20260104.json
│       ├── tvtp_hmm_20251228.pkl
│       └── metadata_20251228.json
└── logs/
    └── refit.log                # Cron job output
```

---

## Performance Targets

| Metric | Target | Notes |
|--------|--------|-------|
| Total execution time | <10 minutes | With `max_iter=100` |
| Data download | <30 seconds | Cached data reused when fresh |
| Feature building | <10 seconds | 756 observations, 6 features |
| Model fitting | <8 minutes | EM algorithm, 3 states |
| Model save/load | <5 seconds | Pickle serialization |

---

## Dependencies

**Existing Modules:**
- `data.downloader.MarketDataDownloader` - Data acquisition
- `data.feature_builder.FeatureBuilder` - Feature engineering
- `models.tvtp_hmm.TVTPHMM` - Core model
- `analysis.feature_selection.FeatureSelectionResult` - Feature config

**New Dependencies:**
- None - uses only standard library + existing packages

---

## Future Enhancements (Out of Scope)

1. **Email/Slack Notifications**: Alert on failures or fallback usage
2. **Model Performance Monitoring**: Track out-of-sample metrics over time
3. **Automatic Feature Re-selection**: Trigger quarterly feature selection
4. **Multi-Model Ensemble**: Maintain both TVTP and classical HMM
5. **Cloud Deployment**: AWS Lambda/GCP Cloud Functions for serverless execution

---

## References

- [progress.md](../../progress.md) - Phase 4.2 requirements
- [HMM_Plan.md](../../HMM_Plan.md) - Section 8.1 Training Pipeline
- [2026-01-04-feature-selection-design.md](2026-01-04-feature-selection-design.md) - Feature selection output format

---

**Design Status**: Complete
**Next Steps**: Implementation → Unit Tests → Integration Test → Production Deployment
