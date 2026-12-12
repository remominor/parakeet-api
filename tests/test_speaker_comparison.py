import asyncio
import dataclasses
import unittest
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
from fastapi import HTTPException
from fastapi.testclient import TestClient

from gateway.audio import DecodedAudio, SAMPLE_RATE, wav_bytes
from gateway.backends import SpeakerModelMetadata
from gateway.manager import MAX_ACTIVE_SPEAKER_COMPARISONS, ModelManager
from gateway.speakers import CampPlusONNX, IdentityService, ReDimNet2ONNX


def wave(amplitude, seconds=2):
    pcm = np.full(int(SAMPLE_RATE * seconds), amplitude, dtype="<i2")
    return "clip.wav", wav_bytes(pcm.tobytes()), "audio/wav"


class ComparisonBackend:
    metadata = CampPlusONNX.metadata

    def __init__(self):
        self.closed = False

    async def embed(self, pcm):
        embedding = np.zeros(512, dtype=np.float32)
        embedding[:2] = [3, 0] if pcm[0] > 0 else [-4, 3]
        return embedding

    async def close(self):
        self.closed = True


class ComparisonRoutes(unittest.TestCase):
    def setUp(self):
        import gateway.app as app

        self.app = app
        self.manager = ModelManager()
        self.backend = ComparisonBackend()
        self.store = Mock()
        self.manager.embedding = self.backend
        self.manager.identity = IdentityService(self.backend, self.store, threshold=None, margin=None)
        self.manager.request_load = Mock(side_effect=AssertionError("unexpected GPU load"))
        self.app.app.state.model = self.manager
        self.app.app.state.started = 0.0
        self.client = TestClient(app.app)
        self.uploads = {"reference": wave(5000), "comparison": wave(-5000)}

    def compare(self, **kwargs):
        return self.client.post("/v1/speakers/compare", files=self.uploads, **kwargs)

    def test_cosine_score_without_enrollment_or_gpu_models(self):
        self.assertTrue(self.client.get("/info").json()["capabilities"]["speaker_comparison"])
        response = self.compare()
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertAlmostEqual(result["score"], -.8, places=6)
        self.assertEqual(result["metric"], "cosine_similarity")
        self.assertEqual(result["model"], "cam++")
        self.assertEqual(result["revision"], "v1.0.2")
        self.assertEqual(result["embedding_dimension"], 512)
        self.assertEqual(result["reference_duration"], 2)
        self.assertEqual(result["comparison_duration"], 2)
        self.assertEqual(result["reference_processed_seconds"], 2)
        self.assertEqual(result["comparison_processed_seconds"], 2)
        self.assertEqual(result["audio_selection"], "raw-prefix-v1")
        self.assertGreaterEqual(result["processing_ms"], 0)

        self.uploads["reference"], self.uploads["comparison"] = self.uploads["comparison"], self.uploads["reference"]
        self.assertEqual(self.compare().json()["score"], result["score"])
        self.assertEqual(self.store.mock_calls, [])
        self.manager.request_load.assert_not_called()

    def test_metadata_from_active_backend_and_actual_processed_duration(self):
        self.backend.metadata = SpeakerModelMetadata("test", "test-embedding", "r2", "d" * 64, "test-v3", 256)
        async def embed(pcm):
            self.assertLessEqual(pcm.size, 15 * SAMPLE_RATE)
            return np.ones(256, dtype=np.float32)

        self.backend.embed = embed
        self.uploads["reference"] = wave(5000, 22)
        response = self.compare()
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["model"], "test")
        self.assertEqual(result["model_id"], "test-embedding")
        self.assertEqual(result["revision"], "r2")
        self.assertEqual(result["artifact_sha256"], "d" * 64)
        self.assertEqual(result["preprocessing"], "test-v3")
        self.assertEqual(result["embedding_dimension"], 256)
        self.assertEqual(result["reference_duration"], 22)
        self.assertEqual(result["reference_processed_seconds"], 15)

    def test_redimnet2_uses_active_metadata_and_caps_voiced_audio(self):
        self.backend.spec = ReDimNet2ONNX.spec
        self.backend.metadata = ReDimNet2ONNX.metadata

        async def embed(pcm):
            self.assertLessEqual(len(pcm), 4 * SAMPLE_RATE)
            return np.ones(ReDimNet2ONNX.dimension, dtype=np.float32)

        self.backend.embed = embed
        enrollment = Mock(voiced=AsyncMock(side_effect=lambda pcm: pcm[::2]))
        self.manager.identity = IdentityService(self.backend, self.store, threshold=.5, margin=.05, enrollment=enrollment)
        self.uploads = {"reference": wave(5000, 10), "comparison": wave(5000, 3)}
        response = self.compare()
        self.assertEqual(response.status_code, 200)
        result = response.json()
        for field, value in dataclasses.asdict(ReDimNet2ONNX.metadata).items():
            self.assertEqual(result[field], value)
        self.assertEqual(result["audio_selection"], "silero-vad-speech-prefix-v1")
        self.assertEqual(result["reference_processed_seconds"], 4)
        self.assertEqual(result["comparison_processed_seconds"], 1.5)
        self.assertEqual(enrollment.voiced.await_count, 2)
        self.assertEqual(self.store.mock_calls, [])

    def test_fallback_comparison_reports_active_campp_metadata(self):
        self.manager.config = dataclasses.replace(
            self.manager.config, identity_backend="redimnet2", identity_fallback_campp=True,
        )
        self.manager.components["identity"] = {"status": "ready", "active_backend": "campp", "requested_backend": "redimnet2"}
        response = self.compare()
        self.assertEqual(response.status_code, 200)
        for field, value in dataclasses.asdict(CampPlusONNX.metadata).items():
            self.assertEqual(response.json()[field], value)

    def test_route_rejects_audio_beyond_decoded_duration_limit(self):
        self.uploads["comparison"] = wave(5000, 3)
        with patch.object(self.app, "MAX_COMPARISON_AUDIO_SECONDS", 2):
            self.assertEqual(self.client.get("/info").json()["limits"]["speaker_comparison_max_audio_seconds"], 2)
            response = self.compare()
        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.json()["error"]["message"], "comparison: decoded audio exceeds 2 seconds")

    def test_each_invalid_input_is_named(self):
        candidates = [
            (400, ("bad.wav", b"garbage", "audio/wav")),
            (422, wave(0)),
            (422, wave(5000, .25)),
        ]
        for field in ("reference", "comparison"):
            for status, upload in candidates:
                with self.subTest(field=field, status=status):
                    saved = self.uploads[field]
                    self.uploads[field] = upload
                    response = self.compare()
                    self.uploads[field] = saved
                    self.assertEqual(response.status_code, status)
                    self.assertTrue(response.json()["error"]["message"].startswith(field + ":"))

    def test_upload_limit_applies_to_each_file(self):
        for field in ("reference", "comparison"):
            with self.subTest(field=field):
                saved = self.uploads[field]
                self.uploads[field] = wave(5000, 3)
                with patch.object(self.app, "SETTINGS", dataclasses.replace(self.app.SETTINGS, limit=70_000)):
                    response = self.compare()
                self.uploads[field] = saved
                self.assertEqual(response.status_code, 413)
                self.assertTrue(response.json()["error"]["message"].startswith(field + ":"))

    def test_auth_and_unavailable_identity(self):
        with patch.object(self.app, "SETTINGS", dataclasses.replace(self.app.SETTINGS, keys=["comparison-key"])):
            self.assertEqual(self.compare().status_code, 401)
            self.assertEqual(self.compare(headers={"X-API-Key": "comparison-key"}).status_code, 200)
        self.manager.identity = None
        self.assertFalse(self.client.get("/info").json()["capabilities"]["speaker_comparison"])
        self.assertEqual(self.compare().status_code, 503)

    def test_inference_error_is_structured(self):
        async def fail(_pcm):
            raise RuntimeError("backend internals")

        self.backend.embed = fail
        with self.assertLogs(self.app.LOG, level="ERROR"):
            response = self.compare()
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["error"]["message"], "speaker_comparison_failed")


class ComparisonLifecycle(unittest.IsolatedAsyncioTestCase):
    async def test_gpu_unload_and_client_cancellation_do_not_close_cpu_inference(self):
        manager = ModelManager()
        backend = ComparisonBackend()
        manager.embedding = backend
        manager.identity = IdentityService(backend, Mock(), threshold=None, margin=None)
        manager.state = "loaded"
        started = asyncio.Event()
        release = asyncio.Event()
        original_embed = backend.embed

        async def blocked_embed(pcm):
            started.set()
            await release.wait()
            self.assertFalse(backend.closed)
            return await original_embed(pcm)

        backend.embed = blocked_embed
        audio = DecodedAudio(np.full(2 * SAMPLE_RATE, .2, dtype=np.float32), 2, False)
        async def compare():
            async with manager.admit_speaker_comparison() as run:
                return await run(lambda identity: identity.compare_audio(audio, audio))

        request = asyncio.create_task(compare())
        await asyncio.wait_for(started.wait(), 2)
        await manager.request_unload()
        await asyncio.wait_for(manager.unload_task, 2)
        self.assertTrue(manager.speaker_comparison_ready)
        self.assertFalse(request.done())

        # A reload may reset GPU component status before committing the new ASR.
        manager.state = "loading"
        manager.components = {"asr": {"status": "loading"}}
        self.assertTrue(manager.speaker_comparison_ready)

        request.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await request
        # The cancelled client's slot remains occupied until its backend work has finished.
        self.assertEqual(manager._speaker_comparison_slots, 1)
        shutdown = asyncio.create_task(manager.shutdown())
        try:
            await asyncio.sleep(0)
            self.assertFalse(manager.speaker_comparison_ready)
            with self.assertRaises(HTTPException) as caught:
                await compare()
            self.assertEqual(caught.exception.status_code, 503)
            self.assertFalse(shutdown.done())
            self.assertFalse(backend.closed)
        finally:
            release.set()
            await asyncio.wait_for(shutdown, 2)
        self.assertTrue(backend.closed)
        self.assertEqual(manager._speaker_comparison_slots, 0)

    async def test_admission_rejects_excess_uploads_and_reuses_released_slots(self):
        from contextlib import AsyncExitStack

        manager = ModelManager()
        manager.identity = IdentityService(ComparisonBackend(), Mock(), threshold=None, margin=None)
        async with AsyncExitStack() as slots:
            for _ in range(MAX_ACTIVE_SPEAKER_COMPARISONS):
                await slots.enter_async_context(manager.admit_speaker_comparison())
            with self.assertRaises(HTTPException) as caught:
                await slots.enter_async_context(manager.admit_speaker_comparison())
            self.assertEqual(caught.exception.status_code, 429)
        async with manager.admit_speaker_comparison():
            pass
