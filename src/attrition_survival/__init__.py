"""Employee attrition survival analysis toolkit (numpy/scipy only, no lifelines)."""
from .km import KaplanMeier, logrank_test
from .cox import CoxPH
from .metrics import harrell_c
from .ph_check import schoenfeld_test

__all__ = ["KaplanMeier", "logrank_test", "CoxPH", "harrell_c", "schoenfeld_test"]
__version__ = "1.0.0"
