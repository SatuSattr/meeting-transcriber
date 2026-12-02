# Meeting Transcriber

A command-line tool that turns meeting recordings into a speaker-attributed
transcript. It combines **speaker diarization** (who spoke when) with
**speech-to-text** (what was said) and writes a single JSON file.

## Features

- Accepts **audio and video containers**: `mp4`, `mkv`, `webm`, `mp3`, `wav`,
  `m4a`, and anything else FFmpeg can decode.
- **Speaker diarization** with [pyannote.audio](https://github.com/pyannote/pyannote-audio).
- **Transcription** with [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
  using word-level timestamps.
- Assigns each word to the speaker it overlaps most, so a speaker change in the
  middle of a Whisper segment is handled correctly.
- Merges consecutive words from the same speaker into readable segments.
- Verbose console output with elapsed timestamps, per-segment previews, and a
  heartbeat during long-running steps.
- Stable JSON schema that is easy to post-process.

## How it works

1. **Decode** — FFmpeg extracts the audio stream and converts it to mono,
   16 kHz, float32 PCM. Video streams are ignored. This makes the pipeline
   independent of container/codec and of `torchaudio` decoding backends.
2. **Diarize** — pyannote produces speaker turns `(start, end, speaker)`.
3. **Transcribe** — faster-whisper transcribes the whole recording once, with
   `word_timestamps=True` and voice activity detection. Transcribing once keeps
   sentence context intact and is much faster than transcribing each turn
   separately.
4. **Align** — every word is assigned to the diarization turn with the largest
   temporal overlap. Words that fall in a gap are assigned to the nearest turn
   (within 1.5 s) or to the previous speaker.
5. **Segment** — consecutive words with the same speaker are merged when the
   pause between them is at most 1 second.

## Requirements

- Linux (tested on Ubuntu 26.04, kernel 7.x)
- Python 3.14+
- [uv](https://docs.astral.sh/uv/)
- `ffmpeg` and `ffprobe` on `PATH`
- A Hugging Face account with access to the pyannote diarization model

```bash
sudo apt install ffmpeg
```

## Installation

```bash
git clone <repository-url> meeting-transcriber
cd meeting-transcriber
uv sync
```

### Model access

The default diarization model (`pyannote/speaker-diarization-3.1`) is gated:

1. Open <https://hf.co/pyannote/speaker-diarization-3.1> and accept the user
   conditions.
2. Log in with the Hugging Face CLI:

```bash
uv run hf auth login
```

If you skip this step, the script stops with a clear error message instead of a
traceback.

## Usage

```bash
uv run python transcribe.py <input> [options]
```

Examples:

```bash
# Video input
uv run python transcribe.py meeting.mp4

# WebM recording with a custom output path
uv run python transcribe.py recording.webm --output out/transcript.json

# Matroska file, smaller/faster model, Indonesian audio
uv run python transcribe.py talk.mkv --model-size medium --language id

# NVIDIA GPU
uv run python transcribe.py meeting.mp4 --device cuda --compute-type float16
```

### Options

| Option | Default | Description |
| --- | --- | --- |
| `audio` | required | Input audio/video file (`mp4`, `mkv`, `webm`, `mp3`, `wav`, `m4a`, ...) |
| `--model-size` | `large-v3-turbo` | Whisper model size (`base`, `small`, `medium`, `large-v3-turbo`, ...) |
| `--output` | `transcript.json` | Output JSON path |
| `--device` | `auto` | `auto`, `cpu`, or `cuda` |
| `--compute-type` | `auto` | `auto`, `int8`, `int8_float16`, `float16`, or `float32` |
| `--language` | `id` | Transcription language code |
| `--diarization-model` | `pyannote/speaker-diarization-3.1` | pyannote pipeline to use |

With `--device auto`, the script uses CUDA when available and falls back to CPU.
With `--compute-type auto`, it uses `int8` on CPU and `float16` on CUDA.

## Output format

```json
{
  "source_audio": "meeting.mp4",
  "speakers": {
    "SPEAKER_00": "Speaker #1",
    "SPEAKER_01": "Speaker #2"
  },
  "segments": [
    {
      "id": 1,
      "start": 0.0,
      "end": 4.82,
      "speaker_id": "SPEAKER_00",
      "text": "Good morning, everyone."
    },
    {
      "id": 2,
      "start": 5.14,
      "end": 8.37,
      "speaker_id": "SPEAKER_01",
      "text": "Thanks for joining."
    }
  ]
}
```

- `start` and `end` are in seconds.
- `speaker_id` contains the raw pyannote label. Use the `speakers` object to map
  it to a display name.
- `text` is the transcript for that segment.

## Console output

The script is verbose by design. Every line is prefixed with elapsed time, and
long operations emit a heartbeat every 15 seconds:

```text
[    0.0s] === Meeting Transcriber ===
[    1.1s] Device         : cpu (compute_type: int8)
[    1.1s] [1/4] Decoding 'meeting.mp4' ke mono 16000 Hz...
[    2.2s]       Selesai decode: 330.0 detik audio.
[    2.3s] [2/4] Speaker diarization...
[   17.3s]   ... masih memuat pipeline diarization (15s berjalan)
[   31.0s]       Selesai: 2 pembicara, 47 turn.
[   31.1s] [3/4] Transkripsi dengan faster-whisper (large-v3-turbo)...
[   31.1s]       [    0.0s ->     5.0s] Good morning, everyone.
[   31.1s]       Progres: 60s / 330s (142 kata)
```

## Performance notes

- Transcription dominates runtime. On CPU, `int8` is used by default.
- On CUDA, pass `--device cuda`; `float16` is selected automatically.
- The full decoded audio is kept in memory (about 230 MB per hour of audio).
- Diarization runs on the same device as Whisper, but pyannote itself is
  PyTorch-based.
- **OpenVINO / Intel iGPU is not used by the current pipeline.** faster-whisper
  runs on CTranslate2, which has no OpenVINO backend. The installed
  `openvino-genai` package is currently unused.

## Troubleshooting

**`ffmpeg tidak ditemukan`**
Install FFmpeg: `sudo apt install ffmpeg`.

**`Gagal memuat 'pyannote/speaker-diarization-3.1'`**
The model license has not been accepted or you are not logged in. Accept the
conditions at <https://hf.co/pyannote/speaker-diarization-3.1>, then run
`uv run hf auth login`.

**`--device cuda diminta, tetapi CUDA tidak tersedia`**
The installed PyTorch build is CPU-only, or no NVIDIA GPU/driver is present.
Use `--device cpu` or install a CUDA-enabled PyTorch build.

**No audio stream found**
The input has no decodable audio track. Check it with
`ffprobe -show_streams <file>`.

## Compatibility notes

The script contains small compatibility shims for the pinned pyannote 3.x line:

- `torchaudio.list_audio_backends` was removed in torchaudio 2.11; the shim
  restores the symbol because pyannote calls it at import time. Audio is passed
  to pyannote as a waveform, so the backend is never actually used.
- `huggingface-hub` 2.x removed the `use_auth_token` argument; the shim maps it
  to `token` so pyannote 3.x can still download models.

## Project layout

```text
meeting-transcriber/
├── transcribe.py   # CLI entry point
├── pyproject.toml  # dependencies and project metadata
├── uv.lock
└── README.md
```
