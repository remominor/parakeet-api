"""Private enrollment recordings and model-specific profile transactions."""
from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import uuid
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from av.error import FFmpegError

from .audio import SAMPLE_RATE, AudioDurationLimitExceeded, decode_audio
from .backends import EmbeddingSpec, SpeakerEmbeddingBackend
from .speakers import CAMPP, REDIMNET2, SpeakerRecord, SpeakerStore, l2_normalize
from .vad import StreamingVad

TARGET_SECONDS = 45
MIN_SECONDS = 10
DEFAULT_MAX_RECORDING_SECONDS = 180
REFERENCE = 4 * SAMPLE_RATE
HOP = 2 * SAMPLE_RATE
VAD_PATH = Path(__file__).with_name("silero_vad.onnx")


class EnrollmentError(ValueError):
    pass


class EnrollmentConflict(RuntimeError):
    pass


class EnrollmentDecodeError(ValueError):
    pass


class EnrollmentDurationError(ValueError):
    pass


@dataclass
class Recording:
    recording_id: str
    metadata: dict
    original: bytes
    accepted: np.ndarray | None = None
    persisted: bool = False


@dataclass
class EnrollmentSnapshot:
    speaker_id: str
    display_name: str | None
    created_at: str
    revision: int
    recordings: list[Recording]


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def speech_windows(speech: np.ndarray):
    if len(speech) < REFERENCE:
        if len(speech):
            yield speech
        return
    for start in range(0, len(speech) - REFERENCE + 1, HOP):
        yield speech[start:start + REFERENCE]


class EnrollmentStore(SpeakerStore):
    """Legacy CAM++ templates remain in place. Recordings and new profiles share one database transaction."""

    def __init__(self, directory: Path, spec: EmbeddingSpec):
        super().__init__(directory)
        self.spec = spec
        self.database = self.directory / "enrollment.sqlite3"
        fd = os.open(self.database, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)
        os.chmod(self.database, 0o600)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS speakers (
                    id TEXT PRIMARY KEY, name TEXT, created TEXT NOT NULL, updated TEXT NOT NULL,
                    revision INTEGER NOT NULL, deleted INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS recordings (
                    speaker TEXT NOT NULL REFERENCES speakers(id) ON DELETE CASCADE,
                    id TEXT NOT NULL, metadata TEXT NOT NULL, original BLOB NOT NULL, accepted BLOB,
                    PRIMARY KEY (speaker, id)
                );
                CREATE TABLE IF NOT EXISTS profiles (
                    speaker TEXT NOT NULL REFERENCES speakers(id) ON DELETE CASCADE,
                    namespace TEXT NOT NULL, embedding BLOB NOT NULL, samples INTEGER NOT NULL,
                    PRIMARY KEY (speaker, namespace)
                );
            """)

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.database)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA secure_delete=ON")
            with db:
                yield db

    def _legacy(self, speaker_id: str) -> SpeakerRecord | None:
        try:
            return super().get(speaker_id)
        except KeyError:
            return None

    def _public_record(self, speaker_id: str, row, legacy: SpeakerRecord | None) -> SpeakerRecord:
        if (row is None and legacy is None) or (row is not None and row["deleted"]):
            raise KeyError(speaker_id)
        if self.spec == CAMPP and (row is None or row["embedding"] is None) and legacy is not None:
            return legacy
        if row is None:
            return SpeakerRecord(speaker_id, legacy.display_name, None, 0, legacy.created_at,
                                 legacy.updated_at, "re_enrollment_required", namespace=self.spec.namespace)
        common = (speaker_id, row["name"], None, 0, row["created"], row["updated"])
        if row["embedding"] is None:
            status = "rebuild_required" if row["has_recordings"] else "re_enrollment_required"
            return SpeakerRecord(*common, status, namespace=self.spec.namespace)
        try:
            embedding = l2_normalize(np.frombuffer(row["embedding"], dtype="<f4"))
            if embedding.shape != (self.spec.dimension,) or row["samples"] <= 0:
                raise ValueError("invalid stored profile")
        except ValueError as exc:
            return SpeakerRecord(*common, "incompatible", str(exc), self.spec.namespace)
        return SpeakerRecord(speaker_id, row["name"], embedding, row["samples"],
                             row["created"], row["updated"], namespace=self.spec.namespace)

    def _rows(self, db, speaker_id: str | None = None):
        query = """
            SELECT s.*, p.embedding, p.samples,
                EXISTS(SELECT 1 FROM recordings r WHERE r.speaker=s.id) AS has_recordings
            FROM speakers s LEFT JOIN profiles p ON p.speaker=s.id AND p.namespace=?
        """
        if speaker_id is None:
            return db.execute(query, (self.spec.namespace,)).fetchall()
        return db.execute(query + " WHERE s.id=?", (self.spec.namespace, speaker_id)).fetchone()

    def get(self, speaker_id: str) -> SpeakerRecord:
        legacy = self._legacy(speaker_id)
        with self.connect() as db:
            return self._public_record(speaker_id, self._rows(db, speaker_id), legacy)

    def list(self) -> list[SpeakerRecord]:
        legacy = {row.speaker_id: row for row in super().list()}
        with self.connect() as db:
            rows = {row["id"]: row for row in self._rows(db)}
        return [
            self._public_record(key, rows.get(key), legacy.get(key))
            for key in sorted(rows.keys() | legacy.keys())
            if key not in rows or not rows[key]["deleted"]
        ]

    def exists(self, speaker_id: str) -> bool:
        try:
            self.get(speaker_id)
            return True
        except KeyError:
            return False

    def snapshot(self, speaker_id: str, *, create: bool = False, name: str | None = None) -> EnrollmentSnapshot:
        legacy = self._legacy(speaker_id)
        with self.connect() as db:
            db.execute("BEGIN")
            row = db.execute("SELECT * FROM speakers WHERE id=?", (speaker_id,)).fetchone()
            if create:
                if (row is None and legacy is not None) or (row is not None and not row["deleted"]):
                    raise FileExistsError(speaker_id)
                return EnrollmentSnapshot(speaker_id, name, timestamp(), row["revision"] if row else 0, [])
            if row is None:
                if legacy is None:
                    raise KeyError(speaker_id)
                return EnrollmentSnapshot(speaker_id, legacy.display_name, legacy.created_at or timestamp(), 0, [])
            if row["deleted"]:
                raise KeyError(speaker_id)
            recordings = [
                Recording(item["id"], json.loads(item["metadata"]), item["original"],
                          np.frombuffer(item["accepted"], dtype="<f4") if item["accepted"] is not None else None,
                          persisted=True)
                for item in db.execute("SELECT * FROM recordings WHERE speaker=? ORDER BY rowid", (speaker_id,))
            ]
            return EnrollmentSnapshot(speaker_id, row["name"], row["created"], row["revision"], recordings)

    def recordings(self, speaker_id: str) -> list[dict]:
        self.get(speaker_id)
        with self.connect() as db:
            return [
                json.loads(row["metadata"]) | {"recording_id": row["id"]}
                for row in db.execute("SELECT id,metadata FROM recordings WHERE speaker=? ORDER BY rowid", (speaker_id,))
            ]

    def publish(self, snapshot: EnrollmentSnapshot, embedding: np.ndarray | None, count: int,
                *, removed: str | None = None) -> SpeakerRecord:
        sid = snapshot.speaker_id
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT revision FROM speakers WHERE id=?", (sid,)).fetchone()
            if (row["revision"] if row else 0) != snapshot.revision:
                raise EnrollmentConflict("enrollment changed concurrently")
            db.execute("""
                INSERT INTO speakers VALUES(?,?,?,?,?,0)
                ON CONFLICT(id) DO UPDATE SET name=excluded.name, created=excluded.created,
                    updated=excluded.updated, revision=excluded.revision, deleted=0
            """, (sid, snapshot.display_name, snapshot.created_at, timestamp(), snapshot.revision + 1))
            if removed is not None:
                db.execute("DELETE FROM recordings WHERE speaker=? AND id=?", (sid, removed))
                db.execute("DELETE FROM profiles WHERE speaker=?", (sid,))
            for recording in snapshot.recordings:
                db.execute("""
                    INSERT INTO recordings VALUES(?,?,?,?,?) ON CONFLICT(speaker,id)
                    DO UPDATE SET metadata=excluded.metadata, accepted=excluded.accepted
                """, (sid, recording.recording_id, json.dumps(recording.metadata), recording.original,
                      None if recording.accepted is None else recording.accepted.astype("<f4", copy=False).tobytes()))
            if embedding is None:
                db.execute("DELETE FROM profiles WHERE speaker=? AND namespace=?", (sid, self.spec.namespace))
            else:
                vector = l2_normalize(embedding)
                if vector.shape != (self.spec.dimension,) or count <= 0:
                    raise ValueError("profile does not match the selected embedding model")
                db.execute("INSERT OR REPLACE INTO profiles VALUES(?,?,?,?)",
                           (sid, self.spec.namespace, vector.astype("<f4").tobytes(), count))
        return self.get(sid)

    def delete(self, speaker_id: str) -> bool:
        legacy = self._legacy(speaker_id)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT revision,deleted FROM speakers WHERE id=?", (speaker_id,)).fetchone()
            if (row is None and legacy is None) or (row is not None and row["deleted"]):
                return False
            db.execute("DELETE FROM profiles WHERE speaker=?", (speaker_id,))
            db.execute("DELETE FROM recordings WHERE speaker=?", (speaker_id,))
            db.execute("""
                INSERT INTO speakers VALUES(?,?,?,?,?,1) ON CONFLICT(id)
                DO UPDATE SET deleted=1, revision=excluded.revision, name=NULL
            """, (speaker_id, None, "", "", row["revision"] + 1 if row else 1))
        super().delete(speaker_id)
        return True


class EnrollmentService:
    def __init__(self, backend: SpeakerEmbeddingBackend, store: EnrollmentStore, minimum_audio: float,
                 *, max_recording_seconds: int = DEFAULT_MAX_RECORDING_SECONDS):
        self.backend = backend
        self.store = store
        self.minimum_audio = minimum_audio
        self.max_recording_seconds = max_recording_seconds
        self._vad_session = None
        self._vad_lock = asyncio.Lock()

    async def voiced(self, pcm: np.ndarray) -> np.ndarray:
        async with self._vad_lock:
            if self._vad_session is None:
                self._vad_session = await asyncio.to_thread(StreamingVad.open_session, VAD_PATH)
        detector = StreamingVad(VAD_PATH, session=self._vad_session)
        return await asyncio.to_thread(detector.voiced_audio, pcm)

    async def analyze(self, original: bytes) -> tuple[np.ndarray, float]:
        try:
            pcm = (await asyncio.to_thread(
                decode_audio, original, max_samples=self.max_recording_seconds * SAMPLE_RATE,
            )).pcm
        except AudioDurationLimitExceeded as exc:
            raise EnrollmentDurationError(f"enrollment recording exceeds {self.max_recording_seconds} seconds of decoded audio") from exc
        except (ValueError, FFmpegError, EOFError) as exc:
            raise EnrollmentDecodeError("could not decode enrollment audio") from exc
        if not np.isfinite(pcm).all() or float(np.sqrt(np.mean(np.square(pcm)))) < 1e-4:
            raise EnrollmentError("insufficient_audio")
        if self.store.spec == REDIMNET2 and float(np.mean(np.abs(pcm) >= .995)) > .01:
            raise EnrollmentError("clipped_audio")
        return pcm, len(pcm) / SAMPLE_RATE

    async def prepare(self, snapshot: EnrollmentSnapshot) -> list[np.ndarray]:
        guided = self.store.spec == REDIMNET2
        legacy_inputs: list[np.ndarray] = []
        pending: list[tuple[Recording, np.ndarray]] = []
        for recording in snapshot.recordings:
            if recording.accepted is not None:
                if not guided and len(recording.accepted) >= self.minimum_audio * SAMPLE_RATE:
                    legacy_inputs.append(recording.accepted[:15 * SAMPLE_RATE])
                continue
            try:
                pcm, duration = await self.analyze(recording.original)
            except (EnrollmentError, EnrollmentDecodeError) as exc:
                if not guided:
                    raise
                recording.accepted = np.empty(0, dtype=np.float32)
                recording.metadata.update(speech_seconds=0.0, warnings=[str(exc)])
                continue
            recording.metadata["duration_seconds"] = round(duration, 3)
            if not guided:
                if duration < self.minimum_audio:
                    raise EnrollmentError("insufficient_audio")
                legacy_inputs.append(pcm[:15 * SAMPLE_RATE])
                continue
            speech = await self.voiced(pcm)
            pending.append((recording, speech))
        if not guided:
            return legacy_inputs

        accepted = [
            item.accepted for item in snapshot.recordings
            if item.accepted is not None and len(item.accepted)
        ]
        if not pending:
            return accepted
        candidates = accepted + [audio for _, audio in pending if len(audio)]
        if sum(map(len, candidates)) < REFERENCE:
            for recording, speech in pending:
                recording.metadata.update(speech_seconds=round(len(speech) / SAMPLE_RATE, 3),
                                          warnings=["reference_pending" if len(speech) else "insufficient_speech"])
            return accepted
        start = np.concatenate(candidates)[:REFERENCE]
        first, second = await self.backend.embed(start[:HOP]), await self.backend.embed(start[HOP:])
        if float(first @ second) < .40:
            raise EnrollmentError("inconsistent_reference")
        for offset, opposite in ((0, second), (SAMPLE_RATE, second), (HOP, first), (3 * SAMPLE_RATE, first)):
            if float((await self.backend.embed(start[offset:offset + SAMPLE_RATE])) @ opposite) < .30:
                raise EnrollmentError("inconsistent_reference")
        reference = await self.backend.embed(start)
        for recording, speech in pending:
            kept = []
            for offset in range(0, len(speech), HOP):
                block = speech[offset:offset + HOP]
                if len(block) >= SAMPLE_RATE and float(reference @ (await self.backend.embed(block))) >= .40:
                    kept.append(block)
            track = np.concatenate(kept) if kept else np.empty(0, dtype=np.float32)
            recording.accepted = track
            warnings = []
            if not len(track):
                warnings.append("insufficient_speech" if len(speech) < SAMPLE_RATE else "possible_other_speaker")
            elif len(speech) - len(track) >= SAMPLE_RATE:
                warnings.append("possible_other_speaker")
            recording.metadata.update(speech_seconds=round(len(track) / SAMPLE_RATE, 3), warnings=warnings)
            if len(track):
                accepted.append(track)
        return accepted

    async def profile(self, snapshot: EnrollmentSnapshot):
        speech = await self.prepare(snapshot)
        seconds = sum(map(len, speech)) / SAMPLE_RATE
        guided = self.store.spec == REDIMNET2
        if not speech or guided and seconds < MIN_SECONDS:
            return None, 0, seconds
        windows = (window for take in speech for window in speech_windows(take)) if guided else iter(speech)
        vectors = [l2_normalize(await self.backend.embed(window)) for window in windows]
        return l2_normalize(np.mean(vectors, axis=0)), len(vectors), seconds


def new_recording(original: bytes, filename: str | None, metadata: dict) -> Recording:
    return Recording(uuid.uuid4().hex, {
        "filename": Path(filename or "audio").name[:200], "created_at": timestamp(),
        **{key: value for key, value in metadata.items() if value},
    }, original)
