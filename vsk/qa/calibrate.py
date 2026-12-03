"""Face threshold calibration (shim; implementation in vsk.qa.engine). Advisory, HOLD."""
from .engine import MIN_NEGATIVE_PAIRS, MIN_POSITIVE_PAIRS, Z95, InsufficientSamples, embeddings_from_faces_dir, recommend_threshold, scores_from_embeddings, wilson_interval  # noqa: F401
