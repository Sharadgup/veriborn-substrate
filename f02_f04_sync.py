"""F02 (SEER/LISTENER) & F04 (60-90s Synchronization Processor Guardrails)."""

from typing import Tuple


def validate_sync_cycle(duration_s: int, fps: int, min_s: int = 60, max_s: int = 90) -> Tuple[bool, str, int]:
    """Enforce bounded 60-90s sync window so sensory capture cannot overflow active memory."""
    if duration_s < min_s or duration_s > max_s:
        return False, f"REJECTED_GUARDRAIL (duration={duration_s}s outside [{min_s},{max_s}]s)", 0
    return True, "ACCEPTED", duration_s * fps
