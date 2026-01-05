"""
Global configuration settings for NVO TVTP-HMM project.
All settings are ASCII-safe with no emojis or special characters.
"""

import logging
import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
CACHE_DIR = DATA_DIR / 'cache'
MODELS_DIR = PROJECT_ROOT / 'saved_models'
LOGS_DIR = PROJECT_ROOT / 'logs'

# Create directories if they don't exist
for directory in [DATA_DIR, CACHE_DIR, MODELS_DIR, LOGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Database settings
CACHE_DB_PATH = CACHE_DIR / 'market_data.db'
CACHE_TTL_DAYS = 1  # Cache staleness threshold

# Data acquisition settings
MARKET_SYMBOLS = {
    'NVO': 'Novo Nordisk ADR',
    '^VIX': 'CBOE Volatility Index',
    'XLV': 'Healthcare Select Sector SPDR',
    'LLY': 'Eli Lilly',
    '^GSPC': 'S&P 500 Index'
}

MAX_RETRIES = 3
RETRY_BACKOFF_BASE = 2  # Exponential backoff: 2^n seconds

# Feature engineering settings
FEATURE_NAMES = [
    'vix_zscore',
    'vix_change_5d',
    'xlv_momentum_20d',
    'nvo_vs_xlv',
    'lly_outperformance',
    'volume_ratio'
]

ROLLING_WINDOW_MAX = 60  # Maximum rolling window (for warmup period)
VOLATILITY_WINDOW = 252  # Annual volatility calculation

# Model settings
N_STATES = 3  # Bull, Neutral, Bear
STATE_NAMES = ['Bull', 'Neutral', 'Bear']

# EM algorithm settings
EM_MAX_ITER = 100
EM_TOLERANCE = 1e-6
BARRIER_PENALTY_WEIGHT = 100.0  # For mean ordering constraint

# Backtest settings
TRAIN_WINDOW_DAYS = 756  # 3 years (252 * 3)
TEST_WINDOW_DAYS = 21    # 1 month
STEP_SIZE_DAYS = 21      # Monthly refit

# Logging configuration
LOG_LEVEL = logging.INFO
LOG_FORMAT = '[%(levelname)s] %(asctime)s - %(name)s - %(message)s'
LOG_DATE_FORMAT = '%Y-%m-%d %H:%M:%S'

def setup_logging(name: str = 'nvo_regime_hmm') -> logging.Logger:
    """
    Configure logging with ASCII-safe format (no emojis).

    Args:
        name: Logger name

    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(LOG_LEVEL)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(LOG_LEVEL)
    formatter = logging.Formatter(LOG_FORMAT, LOG_DATE_FORMAT)
    console_handler.setFormatter(formatter)

    # File handler
    log_file = LOGS_DIR / f'{name}.log'
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(LOG_LEVEL)
    file_handler.setFormatter(formatter)

    # Add handlers if not already present
    if not logger.handlers:
        logger.addHandler(console_handler)
        logger.addHandler(file_handler)

    return logger

# Default logger
logger = setup_logging()
