"""
Inference algorithms for TVTP-HMM

Includes:
- Hamilton filter (forward algorithm with time-varying transitions)
- Kim smoother (backward algorithm)
- Viterbi decoder (most likely state sequence)
"""

from .hamilton_filter import hamilton_filter, hamilton_filter_numba
from .smoother import kim_smoother
from .viterbi import viterbi_decode

__all__ = [
    'hamilton_filter',
    'hamilton_filter_numba',
    'kim_smoother',
    'viterbi_decode'
]
