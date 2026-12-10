"""Frame selection strategies implementing FrameSelector."""

from umlip_al_bench.selectors.random_selector import RandomSelector
from umlip_al_bench.selectors.window_fps import (
    WindowFPSSelector,
    compute_frame_embeddings,
    farthest_point_sampling,
    normalize_frame_descriptors,
)

__all__ = [
    "RandomSelector",
    "WindowFPSSelector",
    "compute_frame_embeddings",
    "farthest_point_sampling",
    "normalize_frame_descriptors",
]
