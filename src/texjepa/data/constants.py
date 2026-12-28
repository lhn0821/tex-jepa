"""Canonical gene sets used for label construction and leakage control.

Any gene used to define the exhaustion label (or strongly correlated with it)
must be excluded from model inputs and downstream linear probes. See
``docs/DATA_REQUIREMENTS.md`` for the leakage-control protocol.
"""

EXHAUSTION_MARKER_GENES: tuple[str, ...] = (
    "PDCD1",
    "HAVCR2",
    "LAG3",
    "TIGIT",
    "TOX",
    "TOX2",
    "CXCL13",
    "ENTPD1",
    "CTLA4",
    "BTLA",
    "CD160",
    "TNFRSF9",
    "LAYN",
    "RGS16",
    "MYO7A",
    "KLRC1",
)

ACTIVATION_MARKER_GENES: tuple[str, ...] = (
    "IL2RA",
    "CD69",
    "CD44",
    "ICOS",
    "TNFRSF4",
    "IFNG",
    "GZMB",
    "PRF1",
    "CCL3",
    "CCL4",
)

NAIVE_MEMORY_MARKER_GENES: tuple[str, ...] = (
    "CCR7",
    "SELL",
    "TCF7",
    "LEF1",
    "IL7R",
    "BACH2",
)

# Sensitivity analysis only: excludes the most direct exhaustion markers while
# retaining broader state information.
CORE_EXHAUSTION_GENES: tuple[str, ...] = (
    "PDCD1",
    "HAVCR2",
    "LAG3",
    "TIGIT",
    "TOX",
    "CXCL13",
    "ENTPD1",
    "CTLA4",
)
