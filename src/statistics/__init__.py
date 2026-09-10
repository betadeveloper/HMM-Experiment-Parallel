"""
Statistics module for robust financial time series analysis
"""

from .robust_statistics import (
    BlockBootstrap,
    NeweyWestHAC,
    DeflatedSharpeRatio,
    PermutationTest,
    robust_statistical_analysis
)

__all__ = [
    'BlockBootstrap',
    'NeweyWestHAC',
    'DeflatedSharpeRatio',
    'PermutationTest',
    'robust_statistical_analysis'
]