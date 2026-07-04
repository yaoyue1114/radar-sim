"""Centralized path management for radar-sim project.

All output path constants are defined here. Import from this module
instead of computing paths with os.path in individual scripts.

Usage:
    from lib.paths import DEMO_SIGNAL_CHAIN, ensure_dir

    ensure_dir(DEMO_SIGNAL_CHAIN)
    fig.savefig(DEMO_SIGNAL_CHAIN / "s01_snr_vs_range.png", dpi=150)
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project root
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Output directories
# ---------------------------------------------------------------------------
OUTPUT_ROOT: Path = PROJECT_ROOT / "output"

# Demo output — organized by module
DEMO_OUTPUT: Path = OUTPUT_ROOT / "demo"
DEMO_SIGNAL_CHAIN: Path = DEMO_OUTPUT / "signal_chain"
DEMO_DISTRIBUTED: Path = DEMO_OUTPUT / "distributed"
DEMO_SOFTWARE_ENG: Path = DEMO_OUTPUT / "software_eng"
DEMO_PHASED_ARRAY: Path = DEMO_OUTPUT / "phased_array"
DEMO_CLUTTER_STAP: Path = DEMO_OUTPUT / "clutter_stap"
DEMO_MIMO: Path = DEMO_OUTPUT / "mimo"
DEMO_DISTRIBUTED_DEEP: Path = DEMO_OUTPUT / "distributed_deep"

# Tutorial output
TUTORIALS_OUTPUT: Path = OUTPUT_ROOT / "tutorials"

# ---------------------------------------------------------------------------
# Data directories (future use)
# ---------------------------------------------------------------------------
DATA_RAW: Path = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED: Path = PROJECT_ROOT / "data" / "processed"

# ---------------------------------------------------------------------------
# Configuration directories
# ---------------------------------------------------------------------------
SCENARIOS_CONFIG: Path = PROJECT_ROOT / "scenarios" / "configs"


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------
def ensure_dir(path: Path) -> Path:
    """Create directory (and parents) if it doesn't exist.

    Parameters
    ----------
    path : Path
        Directory path to ensure exists.

    Returns
    -------
    Path
        The same path, for convenient chaining.
    """
    path.mkdir(parents=True, exist_ok=True)
    return path
