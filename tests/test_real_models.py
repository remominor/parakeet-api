import os
import unittest
from pathlib import Path

import numpy as np


class RealModelTests(unittest.IsolatedAsyncioTestCase):
    @unittest.skipUnless(os.getenv("PARAKEET_REAL_ASR_MODEL"), "set PARAKEET_REAL_ASR_MODEL for opt-in native tests")
    async def test_asr_load_and_run(self):
        from gateway.backends import TranscribeCppASR
        backend = TranscribeCppASR(os.environ["PARAKEET_REAL_ASR_MODEL"], device_selector=os.getenv("PARAKEET_ASR_DEVICE"))
        try:
            result = await backend.transcribe(np.zeros(16000, dtype=np.float32), 1.0)
            self.assertIsInstance(result.text, str)
        finally:
            await backend.close()

    @unittest.skipUnless(os.getenv("PARAKEET_REAL_SPEECH_FIXTURES"), "set PARAKEET_REAL_SPEECH_FIXTURES for speech comparisons")
    async def test_speaker_comparison_on_speech_pairs(self):
        from gateway.audio import SAMPLE_RATE, decode_audio
        from gateway.enrollment import EnrollmentService
        from gateway.speakers import CampPlusONNX, IdentityService, ReDimNet2ONNX

        paths = (
            (CampPlusONNX, os.getenv("PARAKEET_REAL_CAMPP_MODEL")),
            (ReDimNet2ONNX, os.getenv("PARAKEET_REAL_REDIMNET2_MODEL")),
        )
        if not any(path for _, path in paths):
            self.skipTest("set a real CAM++ or ReDimNet2 model path")
        fixtures = Path(os.environ["PARAKEET_REAL_SPEECH_FIXTURES"])

        def load(name):
            return decode_audio((fixtures / name).read_bytes(), max_samples=120 * SAMPLE_RATE)

        reference, same, different = map(load, ("reference.wav", "same-speaker.wav", "different-speaker.wav"))
        generated = load("generated.wav") if (fixtures / "generated.wav").is_file() else None
        for factory, path in paths:
            if not path:
                continue
            with self.subTest(model=factory.__name__):
                backend = factory(path)
                try:
                    enrollment = EnrollmentService(backend, None, 1.5) if factory is ReDimNet2ONNX else None
                    service = IdentityService(backend, None, threshold=None, margin=None, enrollment=enrollment)
                    same_result = await service.compare_audio(reference, same)
                    different_result = await service.compare_audio(reference, different)
                    self.assertGreater(same_result["score"], different_result["score"])
                    self.assertEqual(same_result["model_id"], backend.metadata.model_id)
                    self.assertEqual(same_result["artifact_sha256"], backend.metadata.artifact_sha256)
                    self.assertEqual(same_result["embedding_dimension"], backend.metadata.embedding_dimension)
                    if generated is not None:
                        generated_result = await service.compare_audio(reference, generated)
                        self.assertTrue(-1 <= generated_result["score"] <= 1)
                finally:
                    await backend.close()

    @unittest.skipUnless(os.getenv("PARAKEET_REAL_DIARIZATION_MODEL"), "set PARAKEET_REAL_DIARIZATION_MODEL for opt-in native tests")
    async def test_diarizer_load_and_run(self):
        from gateway.backends import TranscribeCppDiarizer
        backend = TranscribeCppDiarizer(os.environ["PARAKEET_REAL_DIARIZATION_MODEL"], device_selector=os.getenv("PARAKEET_DIARIZATION_DEVICE"))
        try:
            result = await backend.diarize(np.zeros(32000, dtype=np.float32))
            self.assertIsInstance(result, list)
        finally:
            await backend.close()

    @unittest.skipUnless(os.getenv("PARAKEET_REAL_DIARIZATION_MODEL"), "set PARAKEET_REAL_DIARIZATION_MODEL for opt-in native tests")
    async def test_diarizer_stateful_session_api_and_reset(self):
        """Exercise the patched binding without retaining or replaying PCM."""
        from gateway.backends import TranscribeCppDiarizer
        backend = TranscribeCppDiarizer(os.environ["PARAKEET_REAL_DIARIZATION_MODEL"], device_selector=os.getenv("PARAKEET_DIARIZATION_DEVICE"))
        try:
            await backend.diarize(np.zeros(32000, dtype=np.float32), session_id="native-state-test")
            first = backend._speaker_sessions["native-state-test"].native_session
            await backend.diarize(np.zeros(16000, dtype=np.float32), session_id="native-state-test")
            self.assertIs(backend._speaker_sessions["native-state-test"].native_session, first)
            first.reset_sortformer_state()
            self.assertTrue(await backend.reset_speaker_session("native-state-test"))
        finally:
            await backend.close()

    @unittest.skipUnless(os.getenv("PARAKEET_REAL_CAMPP_MODEL"), "set PARAKEET_REAL_CAMPP_MODEL for opt-in native tests")
    async def test_campp_load_and_run(self):
        from gateway.speakers import CampPlusONNX
        backend = CampPlusONNX(os.environ["PARAKEET_REAL_CAMPP_MODEL"])
        try:
            time = np.arange(32000, dtype=np.float32) / 16000
            embedding = await backend.embed((.1 * np.sin(2 * np.pi * 220 * time)).astype(np.float32))
            self.assertEqual(embedding.shape, (512,))
            self.assertAlmostEqual(float(np.linalg.norm(embedding)), 1.0, places=5)
        finally:
            await backend.close()


if __name__ == "__main__":
    unittest.main()
