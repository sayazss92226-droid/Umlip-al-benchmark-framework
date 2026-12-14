"""Frame selection strategies implementing FrameSelector."""

from umlip_al_bench.selectors.quantile_fps import QuantileFPSSelector
from umlip_al_bench.selectors.random_selector import RandomSelector
from umlip_al_bench.selectors.stratified_quantile_fps import (
    StratifiedQuantileFPSSelector,
    extract_config_group,
)
from umlip_al_bench.selectors.window_fps import (
    WindowFPSSelector,
    compute_frame_embeddings,
    farthest_point_sampling,
    normalize_frame_descriptors,
)

__all__ = [
    "QuantileFPSSelector",
    "RandomSelector",
    "StratifiedQuantileFPSSelector",
    "WindowFPSSelector",
    "compute_frame_embeddings",
    "extract_config_group",
    "farthest_point_sampling",
    "normalize_frame_descriptors",
]
