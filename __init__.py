"""
PROJECT BORN v1.0 — 100% Pure Python Standard Library Core Package.
Zero pre-trained models, zero external ML libraries, zero external AI APIs.
Author: Sharad Gupta (ORCID: 0009-0009-6860-6811)
"""

from .f01_substrate import ClampedNeuralGraph
from .f02_f04_sync import validate_sync_cycle
try:
    from .f05_vault import SandboxedDriveStore
except ImportError:
    from f05_vault import SandboxedDriveStore, EphemeralSyncVault, hkdf_sha256
from .f06_control import ControlLoopF06
from .adaptive_core import (
    StrictNeedGatedSubstrate,
    ClampedNonLinearSubstrate,
    DynamicPredictiveSubstrate,
    ProjectBornPurePython,
)

__version__ = "1.0.0"
__all__ = [
    "ClampedNeuralGraph",
    "validate_sync_cycle",
    "SandboxedDriveStore",
    "EphemeralSyncVault",
    "hkdf_sha256",
    "ControlLoopF06",
    "StrictNeedGatedSubstrate",
    "ClampedNonLinearSubstrate",
    "DynamicPredictiveSubstrate",
    "ProjectBornPurePython",
]
