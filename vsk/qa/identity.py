"""Face identity screening (shim; implementation in vsk.qa.engine). No built-in threshold; results are HOLD."""
from .engine import ArcFaceEngine, BACKENDS, FaceBackend, InsightFaceBackend, ThresholdNotConfigured, YuNetSFaceBackend, backend_from_project, cosine, make_backend, require_threshold, score_frames, score_identity, threshold_from_project  # noqa: F401
