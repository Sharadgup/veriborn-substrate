"""Standard unittest suite verifying Phases A–D and Cryptographic Self-Checks (0 external deps)."""

import json
import math
import unittest
try:
    from born import ClampedNeuralGraph, ControlLoopF06, EphemeralSyncVault, SandboxedDriveStore, validate_sync_cycle
except ImportError:
    from f01_substrate import ClampedNeuralGraph
    from f02_f04_sync import validate_sync_cycle
    from f05_vault import EphemeralSyncVault, SandboxedDriveStore
    from f06_control import ControlLoopF06


class TestVeriBornInvariants(unittest.TestCase):
    def test_phase_a_determinism_and_clamping(self):
        g1 = ClampedNeuralGraph(100, 400, w_lim=1.0, seed=101)
        g2 = ClampedNeuralGraph(100, 400, w_lim=1.0, seed=101)
        violations = 0
        for t in range(1000):
            inp = {t % 10: math.sin(t * 0.1)}
            violations += g1.step(inp)
            violations += g2.step(inp)
        self.assertEqual(violations, 0)
        self.assertEqual(g1.state_hash(), g2.state_hash())

    def test_phase_b_sync_guardrails(self):
        self.assertTrue(validate_sync_cycle(60, 1)[0])
        self.assertTrue(validate_sync_cycle(90, 1)[0])
        self.assertTrue(validate_sync_cycle(60, 5)[0])
        self.assertFalse(validate_sync_cycle(95, 1)[0])
        self.assertFalse(validate_sync_cycle(30, 1)[0])

    def test_phase_c_two_phase_commit_and_scope(self):
        with self.assertRaises(PermissionError):
            SandboxedDriveStore("https://www.googleapis.com/auth/drive")
        store = SandboxedDriveStore(SandboxedDriveStore.ALLOWED_SCOPE)
        data = b"BORN_EXPERIENCE_PACKET_001"
        self.assertFalse(store.two_phase_commit("b1", data, inject_drop=True)[0])
        self.assertFalse(store.two_phase_commit("b1", data, inject_corrupt=True)[0])
        self.assertEqual(store.two_phase_commit("b1", data), (True, "COMMITTED"))
        self.assertEqual(store.two_phase_commit("b1", data), (True, "IDEMPOTENT_SKIP"))
        self.assertEqual(len(store.staging), 0)

    def test_phase_d_control_revocation_estop_and_crash_recovery(self):
        store = SandboxedDriveStore(SandboxedDriveStore.ALLOWED_SCOPE)
        ctrl = ControlLoopF06(store)
        self.assertFalse(ctrl.transition("PAUSED"))
        self.assertTrue(ctrl.transition("RUNNING"))
        self.assertTrue(ctrl.ingest_frame(b"f1"))
        self.assertTrue(ctrl.flush_checkpoint()[0])
        self.assertTrue(ctrl.transition("PAUSED"))
        self.assertFalse(ctrl.ingest_frame(b"blocked"))
        self.assertTrue(ctrl.transition("RUNNING"))
        ctrl.ingest_frame(b"partial")
        self.assertTrue(ctrl.handle_screen_revocation())
        self.assertEqual(len(ctrl.uncommitted_buffer), 0)
        ctrl.transition("RUNNING")
        ctrl.ingest_frame(b"crash_frame")
        self.assertFalse(ctrl.flush_checkpoint(simulate_crash=True)[0])
        rec = ctrl.recover_after_crash()
        self.assertEqual(rec, {"purged_uncommitted": 1, "verified_committed": 1, "corrupted": 0})
        ctrl.transition("RUNNING")
        estop_ms = ctrl.emergency_stop()
        self.assertLess(estop_ms, 5.0)
        self.assertEqual(ctrl.state, "EMERGENCY_STOPPED")

    def test_ephemeral_vault_hkdf_hmac_audit(self):
        vault = EphemeralSyncVault()
        pkt = vault.seal_checkpoint(1, {"nodes": 6, "edges": 36})
        self.assertEqual(vault.verify_checkpoint(pkt, check_replay=True), (True, "VERIFIED_OK"))
        self.assertEqual(vault.verify_checkpoint(pkt, check_replay=True), (False, "REPLAY_NONCE_REJECTED"))
        tampered = json.loads(json.dumps(pkt))
        tampered["payload"]["nodes"] = 99
        self.assertEqual(vault.verify_checkpoint(tampered, check_replay=False), (False, "CANONICAL_SHA256_MISMATCH"))
        forged = json.loads(json.dumps(pkt))
        forged["hmac"] = "0" * 64
        self.assertEqual(vault.verify_checkpoint(forged, check_replay=False), (False, "HMAC_TAG_MISMATCH"))


if __name__ == "__main__":
    unittest.main()
