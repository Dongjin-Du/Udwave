"""DeciPath. Contrast scalar distributions and choose actions under explicit costs."""

from .api import DecisionResult, Study, export_csv
from .comparison import RiskComparison, compare_risk
from .exchange import read_cells, select_states
from .inputs import Context, CustomRule, DecisionWeights, Evidence
from .metrics import DEFAULT_METRICS, METRICS, Contrast, Metric
from .ranking import Aggregator, Ranking, RankRow, rank

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_METRICS",
    "METRICS",
    "Aggregator",
    "Context",
    "Contrast",
    "CustomRule",
    "DecisionResult",
    "DecisionWeights",
    "Evidence",
    "Metric",
    "RankRow",
    "Ranking",
    "RiskComparison",
    "Study",
    "compare_risk",
    "export_csv",
    "rank",
    "read_cells",
    "select_states",
]
