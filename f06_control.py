"""F06: Lifecycle Control Loop, Screen-Share Revocation, E-STOP & Atomic Crash Recovery."""

import time
from typing import Dict, List, Tuple
try:
    from .f05_vault import SandboxedDriveStore
except ImportError:
    from f05_vault import SandboxedDriveStore


class ControlLoopF06:
    VALID_TRANSITIONS = {
        "IDLE": {"RUNNING"},
        "RUNNING": {"PAUSED", "STOPPED", "EMERGENCY_STOPPED"},
        "PAUSED": {"RUNNING", "STOPPED", "EMERGENCY_STOPPED"},
        "STOPPED": {"IDLE"},
        "EMERGENCY_STOPPED": {"IDLE"},
    }

    def __init__(self, store: SandboxedDriveStore):
        self.state = "IDLE"
        self.store = store
        self.committed_seq = 0
        self.uncommitted_buffer: List[bytes] = []
        self.audit_log: List[str] = []

    def transition(self, target: str) -> bool:
        if target not in self.VALID_TRANSITIONS.get(self.state, set()):
            self.audit_log.append(f"ILLEGAL:{self.state}->{target}")
            return False
        self.audit_log.append(f"OK:{self.state}->{target}")
        self.state = target
        return True

    def ingest_frame(self, frame: bytes) -> bool:
        if self.state != "RUNNING":
            return False
        self.uncommitted_buffer.append(frame)
        return True

    def flush_checkpoint(self, simulate_crash: bool = False) -> Tuple[bool, str]:
        if not self.uncommitted_buffer:
            return True, "EMPTY"
        batch_id = f"seq_{self.committed_seq + 1}"
        payload = b"|".join(self.uncommitted_buffer)
        if simulate_crash:
            self.store.staging[batch_id] = payload
            self.audit_log.append(f"CRASH_MID_COMMIT:{batch_id}")
            return False, "CRASHED_BEFORE_COMMIT"
        ok, msg = self.store.two_phase_commit(batch_id, payload)
        if ok:
            self.committed_seq += 1
            self.uncommitted_buffer.clear()
        return ok, msg

    def handle_screen_revocation(self) -> bool:
        if self.state == "RUNNING":
            self.uncommitted_buffer.clear()
            self.audit_log.append("SEER_REVOKED_BUFFER_DISCARDED")
            return self.transition("PAUSED")
        return False

    def emergency_stop(self) -> float:
        t0 = time.perf_counter()
        self.uncommitted_buffer.clear()
        self.store.staging.clear()
        self.transition("EMERGENCY_STOPPED")
        return (time.perf_counter() - t0) * 1000.0

    def recover_after_crash(self) -> Dict:
        purged = len(self.store.staging)
        self.store.staging.clear()
        self.uncommitted_buffer.clear()
        verified = sum(
            1
            for bid, meta in self.store.manifests.items()
            if bid in self.store.committed and self.store.committed[bid]["sha256"] == meta["sha256"]
        )
        self.committed_seq = verified
        self.state = "IDLE"
        return {
            "purged_uncommitted": purged,
            "verified_committed": verified,
            "corrupted": len(self.store.manifests) - verified,
        }
