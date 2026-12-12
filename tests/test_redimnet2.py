import asyncio
import dataclasses
import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np

from gateway.audio import SAMPLE_RATE, wav_bytes
from gateway.backends import SpeakerSegment
from gateway.early_identity import EarlyIdentification, EarlyResult, reconcile_early
from gateway.enrollment import EnrollmentConflict, EnrollmentError, EnrollmentService, EnrollmentStore, new_recording
from gateway.speakers import CAMPP, REDIMNET2, ReDimNet2ONNX, SpeakerRecord, SpeakerStore, match_embedding


def voice(index, dimension=192):
    values = np.zeros(dimension, np.float32)
    values[index] = 1
    return values


class FakeRedimNet2:
    spec = REDIMNET2

    async def embed(self, pcm):
        return voice(int(np.mean(pcm) < 0))


class EarlyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.service = FakeRedimNet2()
        self.service.match_audio = AsyncMock(return_value={"status": "unknown"})
        self.emit = AsyncMock()
        self.early = EarlyIdentification(self.service, initial=1, interval=.25, maximum=4, emit=self.emit)

    async def test_exact_first_attempt_and_retry_across_separate_voiced_spans(self):
        self.service.match_audio.side_effect = [
            {"status": "ambiguous"}, {"status": "known", "speaker_id": "alice"},
        ]
        self.early.add(b"\0\0" * 15999, 800)
        self.service.match_audio.assert_not_awaited()
        self.early.add(b"\0\0", 18000)
        await self.early.task
        self.early.add(b"\0\0" * 4000, 18001)
        await self.early.task
        await self.early.end()
        self.assertEqual([len(args.args[0]) for args in self.service.match_audio.await_args_list], [16000, 20000])
        self.assertEqual(self.early.result.spans, ((800, 16799), (18000, 22001)))
        self.emit.assert_awaited_once()

    async def test_short_turn_and_unknown_at_cap(self):
        self.early.add(b"\0\0" * 7999, 0)
        await self.early.end()
        self.service.match_audio.assert_not_awaited()
        self.assertEqual(self.early.result.identity["status"], "unknown")

        self.early = EarlyIdentification(self.service, initial=1, interval=.25, maximum=4, emit=self.emit)
        self.early.add(b"\0\0" * 80000, 0)
        await self.early.task
        self.assertEqual([len(args.args[0]) for args in self.service.match_audio.await_args_list], [16000, 64000])
        self.assertEqual(self.early.result.identity["status"], "unknown")

    async def test_final_can_resolve_without_waiting_for_running_inference(self):
        started, release = asyncio.Event(), asyncio.Event()

        async def delayed(_audio):
            started.set()
            await release.wait()
            return {"status": "known", "speaker_id": "too-late"}

        self.service.match_audio.side_effect = delayed
        self.early.add(b"\0\0" * 16000, 0)
        task = self.early.task
        await started.wait()
        await self.early.end()
        await self.early.finalize()
        release.set()
        await task
        self.assertEqual(self.early.result.identity["status"], "unknown")
        self.emit.assert_awaited_once()

    def test_reconciliation_requires_one_clean_slot_and_no_authoritative_conflict(self):
        evidence = EarlyResult({"status": "known", "speaker_id": "alice"}, 16000, ((1600, 17600),))
        a = SpeakerSegment(.1, 1.1, "speaker_0")
        b = SpeakerSegment(1.2, 2.2, "speaker_1")
        observations = {"speaker_0": {"status": "insufficient_audio"}, "speaker_1": {"status": "known", "speaker_id": "bob"}}
        self.assertEqual(reconcile_early(evidence, [a, b], observations, {})["speaker_0"]["speaker_id"], "alice")
        self.assertEqual(reconcile_early(evidence, [a, dataclasses.replace(b, start=.5)], observations, {}), {})
        self.assertEqual(reconcile_early(evidence, [a, b], observations, {"speaker_0": observations["speaker_1"]}), {})
        self.assertEqual(reconcile_early(evidence, [a, b], observations | {"speaker_0": {"status": "ambiguous"}}, {}), {})


class EnrollmentTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.old = SpeakerStore(self.root)
        self.old.create("alice", "Alice", [voice(0, 512)])
        self.store = EnrollmentStore(self.root, REDIMNET2)
        self.service = EnrollmentService(FakeRedimNet2(), self.store, 1.5)

        async def test_vad(pcm):
            return pcm[abs(pcm) > .05]

        self.service.voiced = test_vad

    @staticmethod
    def take(*segments):
        pcm = np.concatenate([np.full(seconds * SAMPLE_RATE, value, dtype="<i2") for seconds, value in segments])
        return new_recording(wav_bytes(pcm.tobytes()), "test.wav", {"microphone": "desk"})

    async def test_migration_filters_silence_and_background_preserves_legacy_and_rebuilds(self):
        self.assertEqual(self.store.get("alice").compatibility, "re_enrollment_required")
        original_hash = hashlib.sha256((self.root / "alice.json").read_bytes()).hexdigest()
        snapshot = self.store.snapshot("alice")
        snapshot.recordings.extend([self.take((2, 0), (10, 6500), (2, -6500)), self.take((4, 6500))])
        profile, count, seconds = await self.service.profile(snapshot)
        self.assertEqual(seconds, 14)
        self.assertIn("possible_other_speaker", snapshot.recordings[0].metadata["warnings"])
        self.assertEqual(count, 5)
        record = self.store.publish(snapshot, profile, count)
        self.assertEqual(record.display_name, "Alice")
        self.assertEqual(record.embedding.shape, (192,))
        self.assertEqual(match_embedding(profile, [self.old.get("alice")], spec=REDIMNET2, threshold=.5, margin=.05)["status"], "unknown")
        self.assertEqual(EnrollmentStore(self.root, CAMPP).get("alice").embedding.shape, (512,))
        self.assertEqual(hashlib.sha256((self.root / "alice.json").read_bytes()).hexdigest(), original_hash)
        self.assertEqual(self.store.database.stat().st_mode & 0o777, 0o600)
        reopened = self.store.snapshot("alice")
        self.assertEqual(reopened.recordings[0].original, snapshot.recordings[0].original)
        remaining = reopened.recordings.pop(0)
        profile, count, _ = await self.service.profile(reopened)
        self.assertIsNone(profile)
        removed = self.store.publish(reopened, profile, count, removed=remaining.recording_id)
        self.assertEqual(removed.compatibility, "rebuild_required")
        self.assertEqual(len(self.store.recordings("alice")), 1)
        with self.assertRaises(EnrollmentConflict):
            self.store.publish(snapshot, voice(0), 1)

    async def test_refuses_mixed_reference_clipping_and_silence(self):
        snapshot = self.store.snapshot("alice")
        snapshot.recordings = [self.take((2, 6500), (2, -6500), (10, 6500))]
        with self.assertRaisesRegex(EnrollmentError, "inconsistent_reference"):
            await self.service.profile(snapshot)
        snapshot.recordings = [self.take((12, 32767)), self.take((12, 0))]
        profile, count, seconds = await self.service.profile(snapshot)
        self.assertEqual((profile, count, seconds), (None, 0, 0))
        self.assertEqual(snapshot.recordings[0].metadata["warnings"], ["clipped_audio"])
        self.assertEqual(snapshot.recordings[1].metadata["warnings"], ["insufficient_audio"])


class RedimNet2ModelTests(unittest.IsolatedAsyncioTestCase):
    def test_margin_with_two_b3_profiles_and_equal_dimension_checkpoint_isolation(self):
        alice = SpeakerRecord("alice", None, voice(0), 1, "", "", namespace=REDIMNET2.namespace)
        bob = dataclasses.replace(alice, speaker_id="bob", embedding=voice(1))
        foreign = dataclasses.replace(alice, speaker_id="foreign", namespace="other_checkpoint")
        decision = match_embedding(voice(0), [alice, bob, foreign], spec=REDIMNET2, threshold=.5, margin=.05)
        self.assertEqual(decision["speaker_id"], "alice")
        result = match_embedding(voice(0) + voice(1), [alice, bob], spec=REDIMNET2, threshold=.5, margin=.05)
        self.assertEqual(result["status"], "ambiguous")

    async def test_invalid_artifact_rejected_before_session_load(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "redimnet2_b3_multi.onnx"
            path.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "checksum or size mismatch"):
                ReDimNet2ONNX(path)

    @unittest.skipUnless(os.getenv("PARAKEET_REAL_REDIMNET2_MODEL"), "set PARAKEET_REAL_REDIMNET2_MODEL")
    async def test_real_model_variable_lengths_normalization_and_concurrency(self):
        backend = ReDimNet2ONNX(os.environ["PARAKEET_REAL_REDIMNET2_MODEL"])
        try:
            waveform = .2 * np.sin(np.arange(64000, dtype=np.float32) * .1)
            results = await asyncio.gather(*(backend.embed(waveform[:length]) for length in (8000, 16000, 64000)))
            for result in results:
                self.assertEqual(result.shape, (192,))
                self.assertAlmostEqual(np.linalg.norm(result), 1., places=5)
        finally:
            await backend.close()
