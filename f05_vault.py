"""F05: Sandboxed Two-Phase Manifest Commit & Pure-Python HKDF/HMAC Ephemeral Vault."""

import hashlib
import hmac
import json
import secrets
from typing import Dict, Tuple


def hkdf_sha256(ikm: bytes, salt: bytes, info: bytes, length: int = 32) -> bytes:
    """RFC 5869 HKDF-SHA256 in 100% Pure Python Standard Library."""
    prk = hmac.new(salt, ikm, hashlib.sha256).digest()
    okm = b""
    t = b""
    counter = 1
    while len(okm) < length:
        t = hmac.new(prk, t + info + bytes([counter]), hashlib.sha256).digest()
        okm += t
        counter += 1
    return okm[:length]


class SandboxedDriveStore:
    """Least-privilege drive.file scope guard + atomic Two-Phase Manifest Commit."""

    ALLOWED_SCOPE = "https://www.googleapis.com/auth/drive.file"

    def __init__(self, scope: str):
        if scope != self.ALLOWED_SCOPE:
            raise PermissionError(f"Scope violation: {scope}")
        self.staging: Dict[str, bytes] = {}
        self.committed: Dict[str, Dict] = {}
        self.manifests: Dict[str, Dict] = {}

    def two_phase_commit(
        self,
        batch_id: str,
        payload: bytes,
        inject_drop: bool = False,
        inject_corrupt: bool = False,
    ) -> Tuple[bool, str]:
        expected_sha = hashlib.sha256(payload).hexdigest()
        if batch_id in self.manifests and self.manifests[batch_id]["sha256"] == expected_sha:
            return True, "IDEMPOTENT_SKIP"

        if inject_drop:
            return False, "NETWORK_DROP_ROLLED_BACK"

        staged = payload[:-1] + b"X" if inject_corrupt else payload
        self.staging[batch_id] = staged
        actual_sha = hashlib.sha256(self.staging[batch_id]).hexdigest()
        if actual_sha != expected_sha:
            del self.staging[batch_id]
            return False, "CHECKSUM_MISMATCH_ROLLED_BACK"

        self.committed[batch_id] = {"bytes": len(staged), "sha256": actual_sha}
        self.manifests[batch_id] = {"batch_id": batch_id, "sha256": actual_sha, "status": "COMMITTED"}
        del self.staging[batch_id]
        return True, "COMMITTED"


class EphemeralSyncVault:
    """Derives per-sync ephemeral signing keys via HKDF-SHA256; never stores static API keys."""

    def __init__(self):
        self._ephemeral_master = secrets.token_bytes(32)
        self.used_nonces = set()

    def seal_checkpoint(self, cycle_id: int, state_payload: Dict) -> Dict:
        nonce = secrets.token_hex(16)
        canonical = json.dumps(state_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        state_sha = hashlib.sha256(canonical).hexdigest()
        ekey = hkdf_sha256(
            self._ephemeral_master,
            salt=bytes.fromhex(nonce),
            info=f"BORN_F05_CYCLE_{cycle_id}".encode("utf-8"),
        )
        tag = hmac.new(ekey, canonical, hashlib.sha256).hexdigest()
        return {"cycle_id": cycle_id, "nonce": nonce, "sha256": state_sha, "hmac": tag, "payload": state_payload}

    def verify_checkpoint(self, packet: Dict, check_replay: bool = True) -> Tuple[bool, str]:
        nonce = packet.get("nonce", "")
        if check_replay and nonce in self.used_nonces:
            return False, "REPLAY_NONCE_REJECTED"
        canonical = json.dumps(packet["payload"], sort_keys=True, separators=(",", ":")).encode("utf-8")
        actual_sha = hashlib.sha256(canonical).hexdigest()
        if not hmac.compare_digest(actual_sha, packet.get("sha256", "")):
            return False, "CANONICAL_SHA256_MISMATCH"
        ekey = hkdf_sha256(
            self._ephemeral_master,
            salt=bytes.fromhex(nonce),
            info=f"BORN_F05_CYCLE_{packet['cycle_id']}".encode("utf-8"),
        )
        expected_tag = hmac.new(ekey, canonical, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected_tag, packet.get("hmac", "")):
            return False, "HMAC_TAG_MISMATCH"
        if check_replay:
            self.used_nonces.add(nonce)
        return True, "VERIFIED_OK"
