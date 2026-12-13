# Parakeet local speech-intelligence API

A single CUDA container exposes an OpenAI-compatible transcription gateway on
port `5092`. Inference is in-process through transcribe.cpp; there is no CLI
output parsing or speech-engine sidecar. Completed-turn WebSockets retain
Silero VAD and do not provide token-by-token partials.

## Pinned runtime and models

- transcribe.cpp `v0.2.3`, commit `63a44d9239d610b3908e8a66b384924cd4a77217`
- Unified Q8 (default), 731,357,568 bytes,
  `4b50b6dd862bf6e346929aaf4f5eaacec003bfa3f56462d6c874b41ef2f38795`
- transcribe.cpp TDT-v2 Q8 (rollback), 729,574,912 bytes,
  `f0d0e99cebb6d3b83f1f7069b82b5d3c2e39a54545b0da039cb4bafd9c4e5caa`
- Sortformer v2.1 Q8, 139,310,336 bytes,
  `a5dacdc650790266c7a362e54e6bf51952015487edaa606c4e11632bc32442a9`
- English VoxCeleb CAM++, 29,596,978 bytes,
  `357a834f702b80161e5b981182c038e18553c1f2ca752ed6cec2052365d4129b`

The older 903-MB `tdt-0.6b-v2-q8_0.gguf` is a parakeet.cpp artifact and is not
compatible with transcribe.cpp. It is intentionally rejected. Verify the
files with `(cd models && sha256sum -c SHA256SUMS.txt)` (missing historical
files may be reported separately).

## Run

```bash
mkdir -p data/speakers
docker compose up --build
```

Models may be mounted at `/models/{asr,diarization,campp,redimnet2}` or at `/models`.
`PARAKEET_ASR_MODEL_FILE` has precedence; `PARAKEET_MODEL_FILE` remains a
compatibility fallback. Unified is the default. Set
`PARAKEET_ASR_MODEL_FILE=parakeet-tdt-0.6b-v2-Q8_0.gguf` for rollback.

Device selectors should normally be the stable `device_id` reported by
transcribe.cpp (for NVIDIA this is typically a PCI identifier). Bare numeric
registry indices are rejected because they are process-local. `cuda:N` is an
optional convenience selector meaning the Nth CUDA device after filtering out
all non-CUDA backends. When `PARAKEET_DIARIZATION_DEVICE` is empty, Sortformer
inherits `PARAKEET_ASR_DEVICE`; an explicit diarization selector overrides it.
Startup logs report each resolved device's kind, name, and stable `device_id`.

Sortformer and identity are opt-in:

```dotenv
PARAKEET_DIARIZATION_ENABLED=true
PARAKEET_IDENTITY_ENABLED=true
```

The service accepts `parakeet`, `parakeet-en`, and `whisper-1`. It advertises
the actual loaded model as `parakeet-unified-en-0.6b` or
`parakeet-tdt-0.6b-v2`; the exact TDT ID is accepted only while TDT is loaded.

## APIs

`POST /v1/audio/transcriptions` preserves `json`, `text`, `verbose_json`,
`srt`, and `vtt`, file/URL rules, authentication, request IDs, timing headers,
and WAV passthrough semantics. Add `speech_context=diarization` or `full` to a
JSON response. Enriched requests always include timed words and a
`speech_context` object with segments, speakers, attribution, overlap
statistics, component state, timing, and machine-readable degradation errors.
ASR failure fails the request; optional enrichment fails open.

For independent HTTP turns that belong to one household conversation, include
`speaker_session_id` (matching `[a-zA-Z0-9_-]{1,64}`) with a diarization or
full-context transcription, or with `POST /v1/audio/diarizations`. This keeps
only bounded Sortformer AOSC/FIFO state and per-slot semantic identity bindings
in memory; it never stores or replays prior audio. Omit it for the existing
stateless behavior. Reset a session with
`DELETE /v1/audio/diarization-sessions/{session_id}` (idempotent 204). Sessions
expire after `PARAKEET_SPEAKER_SESSION_TTL_SECONDS` (default 3600) and are
bounded by `PARAKEET_SPEAKER_SESSION_MAX` (default 16). The native WebSocket
also accepts a session ID with full speech context.

```bash
curl http://127.0.0.1:5092/v1/audio/transcriptions \
  -H 'Authorization: Bearer YOUR_KEY' \
  -F file=@sample.wav -F model=parakeet \
  -F response_format=verbose_json -F speech_context=full
```

Additional authenticated endpoints:

- `POST /v1/audio/diarizations` (`file` or `audio_url`, `identify=false`)
- `POST /v1/speakers/enroll` (`speaker_id`, optional `display_name`, repeated
  `files`)
- `GET /v1/speakers` and `GET /v1/speakers/{speaker_id}`
- `DELETE /v1/speakers/{speaker_id}`
- `POST /v1/speakers/verify` (one `file`, optional `speaker_id`)
- `POST /v1/speakers/compare` (one `reference` file and one `comparison` file)
- `POST /v1/model/load` and `POST /v1/model/unload`
- `GET /health`, `/readyz`, `/info`, `/stats`, and opt-in `/metrics`

`/readyz` is ASR decisive: optional component degradation does not make the
service unready. GPU memory is process-level because native per-model
allocation is unavailable; component VRAM remains `null` rather than being
invented. Health includes `gpu_memory`, a per-GPU list of UUID and process
memory, while the legacy `vram_allocated_mb`/`vram_reserved_mb` fields are the
sum across those GPUs and are labelled with `gpu_memory_scope=process_total`.

### Compare two speakers

Upload a reference recording and a comparison recording as multipart files.

```bash
curl -fsS http://127.0.0.1:5092/v1/speakers/compare \
  -H 'Authorization: Bearer YOUR_KEY' \
  -F 'reference=@reference.wav' -F 'comparison=@generated.wav'
```

The response includes a raw cosine similarity `score` from -1 to 1. Higher
scores indicate more similar embeddings. The score carries no probability or
identity decision. The active backend reports its short `model` name, full
`model_id`, `revision`, `artifact_sha256`, `preprocessing`, and
`embedding_dimension`. Group benchmark scores by the artifact, preprocessing,
and `audio_selection` identifiers. The `reference_duration` and
`comparison_duration` fields report full decoded seconds. The corresponding
`*_processed_seconds` fields report the audio passed to the embedding backend.
`processing_ms` reports elapsed processing time.

Comparison uses the active CPU speaker model. CAM++ processes up to the
first 15 seconds of each clip. ReDimNet2 uses up to four seconds of detected
speech per clip and reports the model artifact SHA-256 as its revision. Each
clip must satisfy the usual upload byte limit and a 120-second decoded audio
limit. Oversized clips return HTTP 413. The server admits up to two comparisons
at a time, including upload reads, decoding, and inference. If both slots are
busy, it returns HTTP 429. Both limits are advertised in `/info`.
Comparison requires an initialized
speaker identity service and stays available through GPU model unload and
reload. An empty enrollment store works, and comparisons create no speaker
records. Check `capabilities.speaker_comparison` in `/info`, or use the Speaker
comparison panel in the WebUI to play and compare both clips.

For the opt-in speech comparison test, set `PARAKEET_REAL_SPEECH_FIXTURES` to a
directory containing `reference.wav`, `same-speaker.wav` (different text),
and `different-speaker.wav`. An optional `generated.wav` is scored and checked
for a valid result. Set `PARAKEET_REAL_CAMPP_MODEL` and/or
`PARAKEET_REAL_REDIMNET2_MODEL` to the corresponding local model file, then
run `python -m unittest discover -s tests -p test_real_models.py -v`.

### Speaker identity and privacy

CAM++ remains the default. It uses 16 kHz PCM, 80-bin Kaldi fbank,
per-utterance feature mean subtraction, and normalized 512-dimensional
embeddings. CAM++ matching requires the existing
`PARAKEET_IDENTITY_THRESHOLD`. All-speaker matching with multiple profiles
also requires `PARAKEET_IDENTITY_MARGIN`. Without calibration, verification
returns `calibration_required` and reports the candidate score.

ReDimNet2 is an opt-in CPU backend. Use the Ground Control ReDimNet2 B3
multilingual export, which takes 16 kHz mono waveform, includes feature
extraction, and is normalized to 192 dimensions by the gateway.

```sh
mkdir -p models/redimnet2
curl -fL https://raw.githubusercontent.com/jxlarrea/kiosk-satellite-ground-control/ad95dd18b4cd11a773603199ee4ac59839387189/models/redimnet2_b3_multi.onnx \
  -o models/redimnet2/redimnet2_b3_multi.onnx
echo '55525c06fc909f8949b6e34783ab8d69a27c840ff43ff7dc525f9a2c05c7cb72  models/redimnet2/redimnet2_b3_multi.onnx' | sha256sum -c -
```

```dotenv
PARAKEET_IDENTITY_ENABLED=true
PARAKEET_IDENTITY_BACKEND=redimnet2
PARAKEET_REDIMNET2_THRESHOLD=0.50
PARAKEET_REDIMNET2_MARGIN=0.05
PARAKEET_IDENTITY_INITIAL_SPEECH_SECONDS=1.0
PARAKEET_IDENTITY_RETRY_INTERVAL_SECONDS=0.25
PARAKEET_IDENTITY_MAX_SECONDS=4.0
```

The ReDimNet2 score and runner-up margin are provisional. Set
`PARAKEET_IDENTITY_FALLBACK_CAMPP=true` to permit a startup fallback if
ReDimNet2 fails to load. `/health` reports the requested backend, the active
backend, and the reason for fallback. Enrollment writes that depend on the
requested model are unavailable during automatic fallback. Set
`PARAKEET_IDENTITY_BACKEND=campp` and restart for an explicit rollback.

The speaker store retains legacy CAM++ JSON templates. New profiles and
original uploaded recordings are stored in `/data/speakers/enrollment.sqlite3`
(mode `0600`) using checkpoint-specific namespaces. Back up the speaker
directory as voice data. Public APIs return metadata and matching scores.
Docker and Unraid bind mounts must be writable by user `10001:10001` and
private (mode `0700`).

### Guided enrollment and migration

Use the web console to record several conversational takes. Speak from different
positions and distances. ReDimNet2 targets 45 seconds of accepted speech and
requires at least 10 seconds. Silero excludes silence. The first four seconds
must sound consistent across shorter sections before they can serve as a
reference. Later blocks with low agreement are excluded and flagged for review.
This check can miss mixed or overlapping voices. Record alone for enrollment.
Profiles average normalized embeddings from four-second windows with a
two-second hop, using a shorter window for a validated short take.

The existing speaker routes accept the same multipart fields. New operations
use the same API authentication:

| Method | Route | Use |
| --- | --- | --- |
| POST | `/v1/speakers/enrollment-preview` | Analyze repeated `files` and return speech duration and warnings without saving |
| GET | `/v1/speakers/{speaker_id}/recordings` | List recordings and quality metadata |
| POST | `/v1/speakers/{speaker_id}/recordings` | Append repeated `files`, optionally labeled `microphone`, `location`, `position`, or `session`, and rebuild |
| DELETE | `/v1/speakers/{speaker_id}/recordings/{recording_id}` | Remove one recording and recompute the selected profile |
| POST | `/v1/speakers/{speaker_id}/rebuild` | Regenerate the selected profile from saved recordings |

Enrollment and preview accept up to 180 seconds of decoded audio per recording
by default. Set `PARAKEET_ENROLLMENT_MAX_RECORDING_SECONDS` to adjust the limit.
Over-limit recordings return HTTP 413. Existing upload byte and recording count
limits also apply. Rebuilds use the same duration limit when a saved recording
needs to be decoded. If a remaining recording prevents a rebuild during removal,
the requested recording is still removed and the affected profiles need rebuilding.

After switching to ReDimNet2, use **Rebuild profile** on each existing speaker
with saved recordings. For recordings kept elsewhere, select the existing
speaker and append the original audio. A speaker with only a legacy CAM++
template appears as `re_enrollment_required` under ReDimNet2 and retains the
CAM++ template for rollback. Removing a recording invalidates other generated
profiles for that speaker. Rebuild each affected model as needed. Deleting the
speaker removes all of their stored recordings and profiles.

Calibrate from a labeled JSONL file:

```json
{"speaker_id":"alice","audio":"fixtures/alice-1.wav"}
{"speaker_id":"alice","audio":"fixtures/alice-2.wav"}
{"speaker_id":"bob","audio":"fixtures/bob-1.wav"}
```

```bash
python scripts/calibrate-speakers.py manifest.jsonl \
  --model models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx
```

The command reports same/different distributions and candidate threshold and
margin ranges; it never changes configuration. Validate the prebuilt ONNX
against a fresh official export with `scripts/validate-campp-parity.py`; every
fixture must achieve cosine similarity `>= 0.99999`. Torch, Torchaudio, and
ModelScope exist only in `gateway/requirements-campp-parity.txt`, not the
production image.

## WebSockets

- `/v1/audio/transcriptions/ws`: raw PCM16 mono at 16 kHz, native lifecycle
  events, `commit`, `clear`, and per-connection VAD configuration.
- `/v1/realtime`: OpenAI-style transcription sessions, base64 PCM16 at 24 kHz,
  server VAD or manual commit.

Both use the same in-process ASR abstraction and a two-turn ASR queue.
The native WebSocket accepts `?speech_context=full&verbose=true` to enable
speaker events and the final `speech_context` object. An optional
`speaker_session_id` uses existing Sortformer session continuity. With a
ReDimNet2 backend, one `speaker_identification` event per turn reports
`turn_id`, `backend`, `speech_seconds` and `status`, plus the speaker ID and
score when known. The first attempt follows 1.0 second of accumulated speech
and runs as audio arrives. Retries run every 250 ms of added speech, up to
4 seconds. An unresolved turn returns `unknown`. An unavailable backend
returns `unavailable`.

Early identity is turn-level evidence. The final context labels Sortformer
slots using their own audio, with early identity available as a fallback
only for a clean, unambiguous slot lacking enough audio for final matching.
The final `speech_context.early_identity` also carries the turn-level result.
The OpenAI-compatible realtime endpoint retains its transcription contract.
The current LiveKit worker uses completed-turn HTTP uploads and receives its
identity in the final speech context.

## Web UI

Set `PARAKEET_WEBUI_ENABLED=true` and open `/` to use the lightweight manual
speech console. It preserves upload/drop, microphone transcription, playback,
clickable timestamped words, confidence highlighting, re-run, and TXT/JSON/
SRT/VTT export. Speech context defaults to `none`. Sortformer and speaker
identification run when their corresponding speech context is requested.

When enabled by `/info`, the same page renders diarization statistics,
speaker-aware words, identity states and raw speech-context JSON. It can also
collect multiple uploaded or microphone enrollment samples, list compatible
speaker templates, verify a selected speaker (or identify against all), and
delete a speaker after confirmation. The API key remains in `sessionStorage`.
Recorded takes stay in browser memory until submitted. Guided preflight uploads takes for analysis without saving them. Saving enrollment retains the originals in the private speaker store.

## Verification and benchmarking

Normal tests do not download models or require CUDA:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Set `PARAKEET_REAL_ASR_MODEL`, `PARAKEET_REAL_DIARIZATION_MODEL`, and/or
`PARAKEET_REAL_CAMPP_MODEL` and `PARAKEET_REAL_REDIMNET2_MODEL` for opt-in model tests. See the [speaker benchmark](docs/benchmark-speakers.md) for the comparison and manifest format. The benchmark harness
covers 2.5 s, 7.5 s, and 12 s clips and records transcript, words, timings,
model size, and process VRAM:

```bash
python scripts/benchmark.py --output report.json \
  --model-file models/parakeet-unified-en-0.6b-Q8_0.gguf
```

See [the measured RTX 4070 Ti SUPER development report](docs/benchmark-rtx4070ti-super.md)
and use [the report template](docs/benchmark-report-template.md) for old
parakeet.cpp TDT, transcribe.cpp TDT, Unified, sequential/concurrent
Sortformer, and full-stack comparisons. Development may use the RTX 4070 Ti
SUPER, but release latency, concurrency, VRAM, and parity gates must be run on
the RTX 3070. Sequential enrichment is the default; concurrency must not be
enabled without the documented 10% full-context p95 win and adequate headroom.

## Configuration

Important variables are `PARAKEET_API_KEYS`, `PARAKEET_ASR_MODEL_FILE`,
`PARAKEET_DIARIZATION_ENABLED`, `PARAKEET_DIARIZATION_MODEL_FILE`,
`PARAKEET_IDENTITY_ENABLED`, `PARAKEET_IDENTITY_BACKEND`,
`PARAKEET_CAMPP_MODEL_FILE`, `PARAKEET_REDIMNET2_MODEL_FILE`,
`PARAKEET_ASR_DEVICE`, `PARAKEET_DIARIZATION_DEVICE`,
`PARAKEET_SPEAKER_STORE`, `PARAKEET_IDENTITY_THRESHOLD`,
`PARAKEET_IDENTITY_MARGIN`, `PARAKEET_IDENTITY_MINIMUM_AUDIO_MS`, and the
`PARAKEET_SPEAKER_SESSION_TTL_SECONDS`, `PARAKEET_SPEAKER_SESSION_MAX`, and
the `PARAKEET_CAMPP_*THREADS`/`CONCURRENCY` controls. Docker/NVIDIA visibility
controls still determine which devices exist; selectors resolve exact devices
from `transcribe_cpp.backends()` using the semantics above.

Word confidence intentionally changed from parakeet.cpp max probability to the
minimum native entropy-based token confidence belonging to each word.

## Milestone 2

Guest tracking, speech separation, and adaptive speaker enrollment are out of
scope for this milestone.
