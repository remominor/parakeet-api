"""Shared audio decoding for HTTP, ASR, diarization, and speaker identity."""
from __future__ import annotations

import io
import struct
import wave
from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 16_000


class AudioDurationLimitExceeded(ValueError):
    pass


@dataclass(frozen=True)
class DecodedAudio:
    pcm: np.ndarray
    duration: float
    transcoded: bool


def wav_bytes(pcm16: bytes) -> bytes:
    return (
        b"RIFF"
        + struct.pack("<I", 36 + len(pcm16))
        + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1, 1, SAMPLE_RATE, SAMPLE_RATE * 2, 2, 16)
        + b"data"
        + struct.pack("<I", len(pcm16))
        + pcm16
    )


def is_wav(data: bytes) -> bool:
    return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"


def _fast_pcm_wav(data: bytes, max_samples: int | None) -> np.ndarray | None:
    """Return zero-copy-compatible PCM for the legacy WAV passthrough case."""
    if not is_wav(data):
        return None
    try:
        with wave.open(io.BytesIO(data), "rb") as source:
            if (
                source.getnchannels() != 1
                or source.getframerate() != SAMPLE_RATE
                or source.getsampwidth() != 2
                or source.getcomptype() != "NONE"
            ):
                return None
            frame_count = source.getnframes()
            frames = source.readframes(frame_count if max_samples is None else min(frame_count, max_samples + 1))
    except (EOFError, wave.Error):
        return None
    if not frames:
        raise ValueError("audio stream decoded to zero samples")
    if max_samples is not None and len(frames) > 2 * max_samples:
        raise AudioDurationLimitExceeded
    return (np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0).copy()


def decode_audio(data: bytes, *, max_samples: int | None = None) -> DecodedAudio:
    """Decode to mono 16-kHz float32 PCM, rejecting audio beyond any supplied limit."""
    pcm = _fast_pcm_wav(data, max_samples)
    if pcm is not None:
        return DecodedAudio(pcm, len(pcm) / SAMPLE_RATE, False)

    import av
    from av.audio.resampler import AudioResampler

    chunks: list[np.ndarray] = []
    samples = 0

    def append_outputs(outputs) -> None:
        nonlocal samples
        for output in outputs:
            samples += output.samples
            if max_samples is not None and samples > max_samples:
                raise AudioDurationLimitExceeded
            chunks.append(np.frombuffer(output.planes[0], dtype=np.float32, count=output.samples).copy())

    with av.open(io.BytesIO(data)) as container:
        if not container.streams.audio:
            raise ValueError("file contains no audio stream")
        stream = container.streams.audio[0]
        stream.thread_type = "AUTO"
        resampler = AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
        for frame in container.decode(stream):
            append_outputs(resampler.resample(frame))
        append_outputs(resampler.resample(None))
    if not chunks:
        raise ValueError("audio stream decoded to zero samples")
    pcm = np.ascontiguousarray(np.concatenate(chunks), dtype=np.float32)
    return DecodedAudio(pcm, len(pcm) / SAMPLE_RATE, True)


def pcm16_audio(pcm16: bytes) -> DecodedAudio:
    if len(pcm16) % 2:
        raise ValueError("PCM16 byte count must be even")
    pcm = (np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768.0).copy()
    return DecodedAudio(pcm, len(pcm) / SAMPLE_RATE, False)
