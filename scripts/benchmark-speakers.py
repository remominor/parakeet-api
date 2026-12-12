#!/usr/bin/env python3
"""Reproducible CPU latency and held-out open-set speaker identification benchmark."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

import numpy as np
import onnxruntime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gateway.audio import SAMPLE_RATE, decode_audio
from gateway.enrollment import VAD_PATH, speech_windows
from gateway.speakers import CampPlusONNX, ReDimNet2ONNX, l2_normalize
from gateway.vad import StreamingVad

DURATIONS = (.5, 1., 1.5, 2., 4.)
ATTEMPTS = tuple(np.arange(1., 4.01, .25))
PERCENTILES = (50, 95)


def distribution(values):
    if not values:
        return {"n": 0, "p50": None, "p95": None}
    p50, p95 = np.percentile(values, PERCENTILES)
    return {"n": len(values), "p50": round(float(p50), 3), "p95": round(float(p95), 3)}


def read_manifest(path):
    if path is None:
        return []
    rows, seen = [], {}
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        split = row.get("split")
        if split not in {"enroll", "calibration", "test"} or "speaker_id" not in row:
            raise ValueError(f"line {number}: supply a split and speaker_id (null for an unknown voice)")
        speaker = row["speaker_id"]
        if (speaker is not None and (not isinstance(speaker, str) or not speaker)) or (split == "enroll" and speaker is None):
            raise ValueError(f"line {number}: invalid speaker_id")
        audio = (path.parent / row["audio"]).resolve()
        checksum = hashlib.sha256(audio.read_bytes()).hexdigest()
        if checksum in seen:
            raise ValueError(f"line {number}: identical audio also occurs on line {seen[checksum]}")
        seen[checksum] = number
        rows.append(row | {"path": audio})
    return rows


def load_recordings(rows, detector):
    for row in rows:
        pcm = decode_audio(row["path"].read_bytes()).pcm
        frames = list(detector.voiced_frames(pcm))
        row["pcm"] = pcm
        row["speech"] = np.concatenate([samples for _, samples in frames]) if frames else np.empty(0, np.float32)
        row["speech_ends"] = np.concatenate([
            np.arange(offset + 1, offset + len(samples) + 1) for offset, samples in frames
        ]) if frames else np.empty(0, dtype=np.int64)


async def enrollment_profiles(rows, backend, allow_short):
    enrolled = defaultdict(list)
    microphones = defaultdict(set)
    seconds = defaultdict(float)
    for row in rows:
        if row["split"] != "enroll":
            continue
        speaker = row["speaker_id"]
        seconds[speaker] += len(row["speech"]) / SAMPLE_RATE
        if row.get("microphone"):
            microphones[speaker].add(row["microphone"])
        if isinstance(backend, CampPlusONNX):
            windows = [row["pcm"][:15 * SAMPLE_RATE]] if len(row["speech"]) >= SAMPLE_RATE // 2 else []
        else:
            windows = speech_windows(row["speech"]) if len(row["speech"]) >= SAMPLE_RATE // 2 else []
        for window in windows:
            enrolled[speaker].append(await backend.embed(window))
    if not allow_short and any(value < 10 for value in seconds.values()):
        raise ValueError("each enrolled speaker needs 10 voiced seconds (or pass --allow-short-enrollment for a fixture smoke run)")
    labels = sorted(enrolled)
    return labels, np.stack([l2_normalize(np.mean(enrolled[label], axis=0)) for label in labels]) if labels else None, microphones


async def trials(rows, labels, profiles, backend):
    for row in rows:
        if row["split"] == "enroll":
            continue
        row["expected"] = row["speaker_id"] if row["speaker_id"] in labels else None
        row["scores"] = {"expanding": {}, "rolling": {}}
        for duration in sorted(set(DURATIONS + ATTEMPTS)):
            end = round(duration * SAMPLE_RATE)
            if len(row["speech"]) < end or profiles is None:
                continue
            for strategy in ("expanding", "rolling") if duration > 1 else ("expanding",):
                start = max(0, end - SAMPLE_RATE) if strategy == "rolling" else 0
                before = time.perf_counter()
                embedding = await backend.embed(row["speech"][start:end])
                scores = profiles @ embedding
                ordered = np.argsort(-scores, kind="stable")
                top = int(ordered[0])
                margin = float(scores[top] - scores[ordered[1]]) if len(ordered) > 1 else float("inf")
                row["scores"][strategy][duration] = (
                    labels[top], float(scores[top]), margin,
                    row["speech_ends"][end - 1] / SAMPLE_RATE, time.perf_counter() - before,
                )
            if duration <= 1:
                row["scores"]["rolling"][duration] = row["scores"]["expanding"][duration]


def prediction(trial, threshold, margin):
    return trial[0] if trial and trial[1] >= threshold and trial[2] >= margin else None


def calibrate(rows, threshold, margin, max_false_accept):
    trials_1s = [(row["expected"], row["scores"]["expanding"][1.]) for row in rows
                 if row["split"] == "calibration" and 1. in row["scores"]["expanding"]]
    unknown = sum(expected is None for expected, _ in trials_1s)
    known = len(trials_1s) - unknown
    if not known or not unknown:
        return threshold, margin, "provisional; calibration requires known and unknown trials with 1 second of speech"
    # A bounded grid makes calibration reproducible even on large manifests.
    thresholds = sorted(set(np.arange(0., 1.001, .01)) | {threshold})
    margins = sorted(set(np.arange(0., .501, .01)) | {margin})
    expected_known = np.array([expected is not None for expected, _ in trials_1s])
    top_correct = np.array([expected == trial[0] for expected, trial in trials_1s])
    scores = np.array([trial[1] for _, trial in trials_1s])
    separations = np.array([trial[2] for _, trial in trials_1s])
    best = None
    for cutoff in thresholds:
        above_cutoff = scores >= cutoff
        for gap in margins:
            assigned = above_cutoff & (separations >= gap)
            false_accepts = int(np.sum(assigned & ~expected_known))
            if false_accepts / unknown > max_false_accept:
                continue
            correct = int(np.sum(assigned & top_correct))
            confused = int(np.sum(assigned & expected_known & ~top_correct))
            rank = (correct, -confused, -false_accepts, -float(cutoff), -float(gap))
            if best is None or rank > best[0]:
                best = rank, float(cutoff), float(gap)
    return (*best[1:], "calibrated on separate 1-second trials") if best else (threshold, margin, "provisional; no calibration pair met false acceptance constraint")


def describe_outcomes(pairs):
    outcomes, confusion = Counter(), defaultdict(Counter)
    for expected, actual in pairs:
        confusion[expected or "<unknown>"][actual or "<unknown>"] += 1
        if expected is None:
            outcomes["unknown"] += 1
            outcomes["false_accept"] += actual is not None
        else:
            outcomes["known"] += 1
            outcomes["correct"] += actual == expected
            outcomes["false_reject"] += actual is None
            outcomes["confused"] += actual is not None and actual != expected
    metrics = {}
    for key, denominator in (("correct", "known"), ("false_reject", "known"), ("confused", "known"), ("false_accept", "unknown")):
        metrics[key] = {"count": outcomes[key], "rate": outcomes[key] / outcomes[denominator] if outcomes[denominator] else None}
    return {"known": outcomes["known"], "unknown": outcomes["unknown"], **metrics, "confusion_matrix": confusion}


def evaluate(rows, microphones, threshold, margin):
    tests = [row for row in rows if row["split"] == "test"]
    groups = defaultdict(list)
    groups["all"] = tests
    for row in tests:
        for key in ("condition", "microphone", "kind"):
            if row.get(key):
                groups[f"{key}:{row[key]}"].append(row)
        enrolled_mics = microphones.get(row["expected"])
        if enrolled_mics and row.get("microphone"):
            groups["same_microphone" if row["microphone"] in enrolled_mics else "cross_microphone"].append(row)
    results = {}
    for label, recordings in groups.items():
        result = {"recordings": len(recordings), "durations": {}, "progressive": {}}
        for duration in DURATIONS:
            eligible = [r for r in recordings if duration in r["scores"]["expanding"]]
            result["durations"][f"{duration:g}"] = describe_outcomes(
                (row["expected"], prediction(row["scores"]["expanding"][duration], threshold, margin)) for row in eligible
            ) | {"too_short": sum(len(row["speech"]) < duration * SAMPLE_RATE for row in recordings)}
        for strategy in ("expanding", "rolling"):
            pairs, evidence, wall, compute = [], [], [], []
            for row in recordings:
                actual, inference_seconds = None, 0.
                for duration in ATTEMPTS:
                    trial = row["scores"][strategy].get(duration)
                    if trial is None:
                        break
                    inference_seconds += trial[4]
                    actual = prediction(trial, threshold, margin)
                    if actual is not None:
                        if actual == row["expected"]:
                            evidence.append(duration)
                            wall.append(trial[3] + trial[4])
                            compute.append(inference_seconds)
                        break
                pairs.append((row["expected"], actual))
            result["progressive"][strategy] = describe_outcomes(pairs) | {
                "speech_seconds_to_correct": distribution(evidence),
                "estimated_elapsed_seconds_to_correct": distribution(wall),
                "cumulative_embedding_seconds_to_correct": distribution(compute),
            }
        results[label] = result
    return results


async def latency(backend, pcm, repetitions):
    timings = {}
    for duration in DURATIONS:
        waveform = pcm[:round(duration * SAMPLE_RATE)]
        input_tensor = backend.features(waveform) if isinstance(backend, CampPlusONNX) else waveform[None, :]
        for _ in range(3):
            await backend.embed(waveform)
            backend.infer(input_tensor)
        raw, end_to_end = [], []
        for _ in range(repetitions):
            start = time.perf_counter()
            backend.infer(input_tensor)
            raw.append((time.perf_counter() - start) * 1e3)
            start = time.perf_counter()
            await backend.embed(waveform)
            end_to_end.append((time.perf_counter() - start) * 1e3)
        timings[f"{duration:g}"] = {"onnx_ms": distribution(raw), "embedding_ms": distribution(end_to_end)}
    return timings


async def worker(args):
    started = time.perf_counter()
    process_start = time.process_time()
    backend = CampPlusONNX(args.campp, intra_threads=args.threads) if args.worker == "campp" else ReDimNet2ONNX(args.redimnet2, intra_threads=args.threads)
    try:
        rows = read_manifest(args.manifest)
        load_recordings(rows, StreamingVad(VAD_PATH))
        labels, profiles, microphones = await enrollment_profiles(rows, backend, args.allow_short_enrollment)
        await trials(rows, labels, profiles, backend)
        seed = (args.campp_threshold, args.campp_margin) if args.worker == "campp" else (args.redimnet2_threshold, args.redimnet2_margin)
        threshold, margin, calibration = calibrate(rows, *seed, args.max_false_accept)
        pcm = decode_audio(args.latency_audio.read_bytes()).pcm
        if len(pcm) < 4 * SAMPLE_RATE:
            raise ValueError("--latency-audio must be at least 4 seconds")
        before = time.perf_counter()
        cpu_before = time.process_time()
        timings = await latency(backend, pcm, args.repetitions)
        latency_wall = time.perf_counter() - before
        latency_cpu = time.process_time() - cpu_before
        elapsed = time.perf_counter() - started
        cpu = time.process_time() - process_start
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return {"threads": args.threads, "threshold": threshold, "margin": margin,
                "calibration": calibration, "enrolled_speakers": len(labels),
                "latency": timings, "evaluation": evaluate(rows, microphones, threshold, margin),
                "resources": {"wall_seconds": elapsed, "process_cpu_seconds": cpu,
                              "latency_cpu_seconds": latency_cpu,
                              "latency_mean_cpu_percent_of_one_core": latency_cpu / latency_wall * 100,
                              "peak_rss_mib": rss / (1024 ** 2 if sys.platform == "darwin" else 1024)}}
    finally:
        await backend.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--campp", type=Path, default=ROOT / "models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx")
    parser.add_argument("--redimnet2", type=Path, default=ROOT / "models/redimnet2_b3_multi.onnx")
    parser.add_argument("--latency-audio", type=Path, default=ROOT / "sample.wav")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=40)
    parser.add_argument("--campp-threshold", type=float, default=.50)
    parser.add_argument("--campp-margin", type=float, default=.05)
    parser.add_argument("--redimnet2-threshold", type=float, default=.50)
    parser.add_argument("--redimnet2-margin", type=float, default=.05)
    parser.add_argument("--max-false-accept", type=float, default=0.)
    parser.add_argument("--allow-short-enrollment", action="store_true")
    parser.add_argument("--worker", choices=("campp", "redimnet2"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.threads, args.repetitions) < 1 or not 0 <= args.max_false_accept <= 1:
        parser.error("positive threads and repetitions and a false acceptance bound in [0,1] are required")
    if args.worker:
        print(json.dumps(asyncio.run(worker(args))))
    else:
        cpu_name = platform.processor()
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            cpu_name = next((line.split(":", 1)[1].strip() for line in cpuinfo.read_text().splitlines() if line.startswith("model name")), cpu_name)
        result = {"platform": platform.platform(), "cpu": cpu_name, "onnxruntime": onnxruntime.__version__,
                  "repetitions": args.repetitions, "fixture_smoke": args.allow_short_enrollment, "models": {}}
        for model in ("campp", "redimnet2"):
            command = [sys.executable, __file__, *sys.argv[1:], "--worker", model]
            result["models"][model] = json.loads(subprocess.check_output(command, text=True))
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
