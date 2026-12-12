"""Incremental speaker evidence for one streaming turn."""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from .audio import SAMPLE_RATE, pcm16_audio
from .backends import SpeakerSegment
from .speakers import REDIMNET2, IdentityService

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class EarlyResult:
    identity: dict
    speech_samples: int
    spans: tuple[tuple[int, int], ...] = ()

    def public(self, backend: str | None) -> dict:
        return {"backend": backend, "speech_seconds": round(self.speech_samples / SAMPLE_RATE, 4), **self.identity}


class EarlyIdentification:
    def __init__(self, service: IdentityService | None, *, initial: float, interval: float,
                 maximum: float, emit):
        self.service = service
        self.backend = getattr(getattr(service, "spec", None), "key", None)
        self.enabled = self.backend == REDIMNET2.key
        self.next_attempt = round(initial * SAMPLE_RATE)
        self.interval = round(interval * SAMPLE_RATE)
        self.maximum = round(maximum * SAMPLE_RATE)
        self.emit = emit
        self.audio = bytearray()
        self.spans: list[tuple[int, int]] = []
        self.count = 0
        self.ended = False
        self.task: asyncio.Task | None = None
        self.result: EarlyResult | None = None
        self.resolve_lock = asyncio.Lock()

    def add(self, audio: bytes, start: int) -> None:
        if not self.enabled or self.result is not None or self.count >= self.maximum:
            return
        length = min(len(audio) // 2, self.maximum - self.count)
        self.audio.extend(audio[:length * 2])
        self.spans.append((start, start + length))
        self.count += length
        if self.task is None and self.count >= self.next_attempt:
            self.task = asyncio.create_task(self._run())

    def _evidence(self, samples: int) -> tuple[tuple[int, int], ...]:
        spans = []
        for start, end in self.spans:
            end = min(end, start + samples)
            if spans and spans[-1][1] == start:
                spans[-1] = (spans[-1][0], end)
            else:
                spans.append((start, end))
            samples -= end - start
            if not samples:
                break
        return tuple(spans)

    async def _run(self):
        try:
            while self.count >= self.next_attempt and self.result is None:
                samples = self.next_attempt
                self.next_attempt = self.maximum + 1 if samples == self.maximum else min(samples + self.interval, self.maximum)
                identity = await self.service.match_audio(pcm16_audio(bytes(self.audio[:samples * 2])).pcm)
                if identity["status"] == "known":
                    await self._resolve(EarlyResult(identity, samples, self._evidence(samples)))
                    return
                # When inference trails incoming audio, evaluate the latest due window.
                if self.count >= self.next_attempt:
                    if self.count == self.maximum:
                        self.next_attempt = self.maximum
                    else:
                        self.next_attempt += ((self.count - self.next_attempt) // self.interval) * self.interval
            if self.ended or self.count >= self.maximum:
                await self.finalize()
        except asyncio.CancelledError:
            raise
        except Exception:
            LOG.exception("early speaker identification failed")
            if self.result is None:
                await self._resolve(EarlyResult({"status": "unavailable"}, self.count))
        finally:
            self.task = None

    async def end(self):
        self.ended = True
        if self.task is None:
            await self.finalize()

    async def _resolve(self, result: EarlyResult):
        async with self.resolve_lock:
            if self.result is None:
                self.result = result
                await self.emit(result, self.backend)

    async def finalize(self):
        await self._resolve(EarlyResult({"status": "unknown" if self.enabled else "unavailable"}, self.count))

    def cancel(self):
        if self.task is not None:
            self.task.cancel()


def reconcile_early(result: EarlyResult, segments: list[SpeakerSegment], observations: dict,
                    bindings: dict) -> dict[str, dict]:
    """Offer a turn-local label for one clean slot with otherwise insufficient evidence."""
    if result.identity.get("status") != "known" or not result.spans:
        return {}
    speaker_id = result.identity["speaker_id"]
    if any(item.get("speaker_id") == speaker_id for item in (*observations.values(), *bindings.values())):
        return {}
    evidence = [(start / SAMPLE_RATE, end / SAMPLE_RATE) for start, end in result.spans]
    coverage: dict[str, float] = {}
    # Sortformer can emit adjacent or overlapping intervals for a single slot.
    # Merge those intervals before computing coverage.
    for slot in {segment.speaker_slot or segment.speaker for segment in segments}:
        intervals: list[list[float]] = []
        for segment in sorted(segments, key=lambda item: item.start):
            if (segment.speaker_slot or segment.speaker) != slot:
                continue
            if intervals and segment.start <= intervals[-1][1]:
                intervals[-1][1] = max(intervals[-1][1], segment.end)
            else:
                intervals.append([segment.start, segment.end])
        intersection = sum(max(0, min(end, b) - max(start, a)) for a, b in intervals for start, end in evidence)
        if intersection > 1e-6:
            coverage[slot] = intersection
    if len(coverage) != 1:
        return {}
    slot, duration = next(iter(coverage.items()))
    if (duration < .90 * result.speech_samples / SAMPLE_RATE or slot in bindings
            or observations.get(slot, {}).get("status") != "insufficient_audio"):
        return {}
    return {slot: result.identity | {"source": "early"}}
