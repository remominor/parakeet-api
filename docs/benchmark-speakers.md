# Speaker identification benchmark

Run the same manifest through both CPU backends. The script starts each
backend in its own process for separate CPU and peak RSS measurements.

```sh
python scripts/benchmark-speakers.py --manifest /path/to/speakers.jsonl \
  --threads 2 --repetitions 40 > speaker-results.json
```

One JSON object per recording. Use disjoint recordings for enrollment,
calibration, and testing. Provide known and unknown recordings in both
calibration and testing. Paths are relative to the manifest. Use
`null` for unknown speakers.

```jsonl
{"split":"enroll","speaker_id":"alice","audio":"enroll/alice-01.wav","microphone":"desk"}
{"split":"calibration","speaker_id":"alice","audio":"calibration/alice-01.wav","microphone":"desk"}
{"split":"calibration","speaker_id":null,"audio":"calibration/visitor-01.wav"}
{"split":"test","speaker_id":"alice","audio":"test/alice-01.wav","microphone":"kitchen","kind":"command","condition":"background_tv"}
{"split":"test","speaker_id":null,"audio":"test/visitor-01.wav","microphone":"kitchen","kind":"command","condition":"overlap"}
```

Include multiple enrolled speakers, at least ten voiced enrollment seconds
per speaker, and several sessions per microphone. Use a separate evaluation
recording for each condition you want to measure. For overlap, label the
intended speaker or use an unknown trial if the correct outcome is rejection.
The script rejects identical audio files across the manifest. Omit the
manifest to measure latency only.

Both models receive the same recordings. CAM++ uses its legacy enrollment
recipe and ReDimNet2 uses normalized four-second windows with two-second hops
on labeled, VAD-filtered enrollment speech. This controlled benchmark does
not apply the ReDimNet2 guided enrollment contamination gate. It applies the
same VAD to both test inputs and calibrates each model's threshold and margin
on separate one-second clips, subject to the configured unknown false
acceptance bound. It reports the trial counts and confusion matrix alongside
rates. A single enrolled identity cannot measure enrolled-speaker confusion.

The fixed-duration report uses the specified quantity of voiced speech and
lists how many clips were too short. The progressive report counts outcomes
for all clips, including short turns that remain unknown. It compares
expanding speech with a one-second rolling window at 250 ms intervals.
Elapsed-time estimates include recording time up to the deciding voiced
sample and the final embedding calculation. Measure WebSocket, network,
and concurrent-service latency separately. The script reports both ONNX
latency and full embedding latency, including CAM++ feature extraction.

## Local fixture run

Ryzen 7 5700X3D, ONNX Runtime 1.24.1, two inference threads per backend,
40 timed repetitions per duration. Inference timing used the same
`sample.wav` slices. The local CAM++ English example files supplied one
enrollment recording, one separate known-speaker recording, and one unknown
recording. The smoke run used `--allow-short-enrollment`. Both sets of
thresholds were provisional because there were no calibration clips.

```sh
manifest=$(mktemp)
fixtures="$PWD/models/speech_campplus_sv_en_voxceleb_16k/examples"
printf '%s\n' \
  "{\"split\":\"enroll\",\"speaker_id\":\"fixture-1\",\"audio\":\"$fixtures/speaker1_a_en_16k.wav\"}" \
  "{\"split\":\"test\",\"speaker_id\":\"fixture-1\",\"audio\":\"$fixtures/speaker1_b_en_16k.wav\"}" \
  "{\"split\":\"test\",\"speaker_id\":null,\"audio\":\"$fixtures/speaker2_a_en_16k.wav\"}" > "$manifest"
python scripts/benchmark-speakers.py --manifest "$manifest" --allow-short-enrollment
```

| Voiced seconds | CAM++ ONNX P50/P95 ms | B3 ONNX P50/P95 ms | CAM++ full P50/P95 ms | B3 full P50/P95 ms | CAM++ known correct | B3 known correct |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 | 5.5 / 6.3 | 13.5 / 14.6 | 6.4 / 7.0 | 13.5 / 14.8 | 0/1 | 0/1 |
| 1.0 | 9.0 / 9.9 | 22.6 / 23.9 | 10.5 / 11.1 | 22.7 / 24.3 | 0/1 | 1/1 |
| 1.5 | 11.9 / 12.9 | 33.7 / 34.7 | 14.2 / 15.5 | 33.9 / 35.6 | 0/1 | 1/1 |
| 2.0 | 14.8 / 16.0 | 43.9 / 44.9 | 17.9 / 18.4 | 43.9 / 45.4 | 1/1 | 1/1 |
| 4.0 | 27.0 / 27.8 | 84.9 / 86.5 | 31.9 / 33.1 | 84.7 / 86.8 | 1/1 | 1/1 |

Expanding speech first identified the known clip at 1.00 voiced seconds with
ReDimNet2 (1.66 seconds estimated elapsed) and 1.75 voiced seconds with CAM++
(2.60 seconds estimated elapsed). ReDimNet2's rolling window also matched at
1.00 voiced seconds. CAM++'s rolling window never matched that clip. Both
backends rejected the one unknown recording at every tested duration. Peak
RSS for the benchmark processes was 254 MiB for ReDimNet2 and 166 MiB for
CAM++. Both used about two logical CPU cores in the continuous latency loop.

The deployment CPU, realistic commands, cross-microphone accuracy, TV,
overlap, and enrolled-speaker confusion remain unmeasured. Keep CAM++ as the
default pending separate calibration and held-out deployment recordings.
