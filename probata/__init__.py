"""Probata: activity-directed protein retrieval from frozen protein-language-model embeddings.

The package holds the scoring stages that turn per-protein embeddings into the held-out
ranks the paper reports: background whitening, direct reference retrieval, the fitted
logistic readouts, the sequence baselines and the grouped evaluation. The statistics that
turn ranks into endpoint and collection results live in ``scripts/analyse.py``.
"""

__all__ = [
    "cohort",
    "classifiers",
    "embeddings",
    "evaluation",
    "retrieval",
    "sequence_baselines",
    "whitening",
]
