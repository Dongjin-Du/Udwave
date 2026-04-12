"""
udwave — Ultrasonic Damage Detection via Wave Analysis
======================================================
A toolkit for detecting structural damage in pipes using ultrasonic
guided wave pitch-catch measurements.

Public API
----------
    from udwave import compute_DI
    from udwave import select_best_di
    from udwave import optimise_threshold
    from udwave import detect
"""

from .damage_indicators  import compute_DI, SINGLE_SENSOR_DIs, DUAL_SENSOR_DIs, ALL_DIs
from .select_di          import select_best_di
from .optimise_threshold import optimise_threshold
from .detect             import detect

__version__ = "1.0.0"
__author__  = "Dongjin Du, Pranav M. Karve, Samantha Rubin, Sankaran Mahadevan, Svetlana Lawrence"
__license__ = "MIT"
