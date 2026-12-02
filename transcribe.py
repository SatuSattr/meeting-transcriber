#!/usr/bin/env python3

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time

import numpy as np

SAMPLE_RATE = 16000
MAX_WORD_GAP = 1.0
MIN_UNKNOWN_DISTANCE = 1.5

START_TIME = time.monotonic()


def log(message):
    elapsed = time.monotonic() - START_TIME
    print(f"[{elapsed:7.1f}s] {message}", flush=True)


class Heartbeat:
    def __init__(self, label, interval=15.0):
        self.label = label
        self.interval = interval
        self._stop = threading.Event()
        self._thread = None
        self._started_at = None

    def _run(self):
        while not self._stop.wait(self.interval):
            duration = time.monotonic() - self._started_at
            log(f"  ... masih {self.label} ({duration:.0f}s berjalan)")

    def __enter__(self):
        self._started_at = time.monotonic()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc_info):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        return False


def load_audio(path):
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg tidak ditemukan. Install dulu: sudo apt install ffmpeg"
        )

    command = [
        "ffmpeg",
        "-nostdin",
        "-v", "error",
        "-i", path,
        "-vn",
        "-ac", "1",
        "-ar", str(SAMPLE_RATE),
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "pipe:1",
    ]
    process = subprocess.run(command, capture_output=True)
    if process.returncode != 0:
        detail = process.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Gagal mengekstrak audio dari '{path}': {detail}")

    audio = np.frombuffer(process.stdout, dtype=np.float32)
    if audio.size == 0:
        raise RuntimeError(f"File '{path}' tidak memiliki stream audio yang bisa dibaca.")

    return np.array(audio, dtype=np.float32, copy=True)


def patch_torchaudio():
    try:
        import torchaudio
    except ImportError:
        return

    if not hasattr(torchaudio, "list_audio_backends"):
        torchaudio.list_audio_backends = lambda: ["soundfile", "ffmpeg"]


def patch_huggingface_hub():
    import huggingface_hub

    original = huggingface_hub.hf_hub_download
    if getattr(original, "_pyannote_compat", False):
        return

    def hf_hub_download(*args, **kwargs):
        if "use_auth_token" in kwargs:
            kwargs["token"] = kwargs.pop("use_auth_token")
        return original(*args, **kwargs)

    hf_hub_download._pyannote_compat = True
    huggingface_hub.hf_hub_download = hf_hub_download


def resolve_device(requested):
    import torch

    if requested == "auto":
        if torch.cuda.is_available():
            log("CUDA terdeteksi, memakai GPU.")
            return "cuda"
        log("CUDA tidak tersedia, memakai CPU.")
        return "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda diminta, tetapi CUDA tidak tersedia.")
    return requested


def resolve_compute_type(compute_type, device):
    if compute_type != "auto":
        return compute_type
    return "float16" if device == "cuda" else "int8"


def load_diarization_pipeline(model_name, device):
    import torch
    from pyannote.audio import Pipeline

    pipeline = Pipeline.from_pretrained(model_name)
    if pipeline is None:
        raise RuntimeError(
            f"Gagal memuat '{model_name}'. Biasanya karena lisensi model belum "
            f"diterima: buka https://hf.co/{model_name}, klik 'Agree', lalu login "
            "(`uv run hf auth login`)."
        )

    pipeline.to(torch.device(device))
    return pipeline


def diarize(pipeline, audio):
    import torch

    waveform = torch.from_numpy(audio).unsqueeze(0)
    output = pipeline({"waveform": waveform, "sample_rate": SAMPLE_RATE})

    annotation = getattr(output, "speaker_diarization", output)

    turns = [
        (float(turn.start), float(turn.end), str(speaker))
        for turn, _, speaker in annotation.itertracks(yield_label=True)
    ]
    turns.sort(key=lambda item: (item[0], item[1]))
    return turns


def is_hallucination(segment):
    return segment.no_speech_prob > 0.6 and segment.avg_logprob < -0.5


def transcribe_words(audio, model, language):
    segment_iter, info = model.transcribe(
        audio,
        language=language,
        beam_size=5,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
        word_timestamps=True,
        condition_on_previous_text=False,
    )

    duration = getattr(info, "duration", None) or len(audio) / SAMPLE_RATE
    log(f"      Bahasa terdeteksi: {info.language} "
        f"(probabilitas {info.language_probability:.2f}), durasi {duration:.1f}s")

    words = []
    last_reported = 0.0
    for segment in segment_iter:
        if is_hallucination(segment):
            log(f"      Lewati segmen {segment.start:.1f}-{segment.end:.1f}s "
                "(terdeteksi bukan ucapan)")
            continue

        preview = " ".join(segment.text.split())
        if len(preview) > 90:
            preview = preview[:87] + "..."
        log(f"      [{segment.start:7.1f}s -> {segment.end:7.1f}s] {preview}")

        if segment.words:
            for word in segment.words:
                if word.word and word.word.strip():
                    words.append((float(word.start), float(word.end), word.word))
        elif segment.text.strip():
            words.append((float(segment.start), float(segment.end), segment.text))

        if segment.end - last_reported >= 60.0:
            last_reported = segment.end
            log(f"      Progres: {segment.end:.0f}s / {duration:.0f}s "
                f"({len(words)} kata)")

    return words


def _overlap(start_a, end_a, start_b, end_b):
    return max(0.0, min(end_a, end_b) - max(start_a, start_b))


def _nearest_distance(moment, start, end):
    if moment < start:
        return start - moment
    if moment > end:
        return moment - end
    return 0.0


def assign_speakers(words, turns):
    if not turns:
        return [(start, end, token, "SPEAKER_00") for start, end, token in words]

    assigned = []
    previous_speaker = None
    turn_index = 0
    num_turns = len(turns)

    for start, end, token in words:
        effective_end = end if end > start else start + 0.01
        midpoint = (start + effective_end) / 2.0

        while turn_index < num_turns and turns[turn_index][1] < start:
            turn_index += 1

        best_speaker = None
        best_overlap = -1.0
        index = turn_index
        while index < num_turns and turns[index][0] <= effective_end:
            turn_start, turn_end, speaker = turns[index]
            overlap = _overlap(start, effective_end, turn_start, turn_end)
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = speaker
            index += 1

        if best_speaker is None or best_overlap <= 0.0:
            nearest = None
            nearest_distance = float("inf")
            for turn_start, turn_end, speaker in turns:
                distance = _nearest_distance(midpoint, turn_start, turn_end)
                if distance < nearest_distance:
                    nearest_distance = distance
                    nearest = speaker
            if nearest is not None and nearest_distance <= MIN_UNKNOWN_DISTANCE:
                best_speaker = nearest
            elif previous_speaker is not None:
                best_speaker = previous_speaker
            else:
                best_speaker = nearest if nearest is not None else "SPEAKER_00"

        previous_speaker = best_speaker
        assigned.append((start, effective_end, token, best_speaker))

    return assigned


def join_tokens(tokens):
    text = "".join(tokens) if any(token.startswith(" ") for token in tokens) else " ".join(tokens)
    return " ".join(text.split())


def build_segments(assigned_words, max_gap=MAX_WORD_GAP):
    raw_segments = []
    current = None

    for start, end, token, speaker in assigned_words:
        if (
            current is not None
            and current["speaker_id"] == speaker
            and start - current["end"] <= max_gap
        ):
            current["tokens"].append(token)
            current["end"] = max(current["end"], end)
        else:
            if current is not None:
                raw_segments.append(current)
            current = {"speaker_id": speaker, "start": start, "end": end, "tokens": [token]}

    if current is not None:
        raw_segments.append(current)

    segments = []
    for segment in raw_segments:
        text = join_tokens(segment["tokens"])
        if not text:
            continue
        segments.append(
            {
                "id": len(segments) + 1,
                "start": round(segment["start"], 2),
                "end": round(segment["end"], 2),
                "speaker_id": segment["speaker_id"],
                "text": text,
            }
        )
    return segments


def main():
    parser = argparse.ArgumentParser(
        description="CLI Meeting Transcriber with Speaker Diarization"
    )
    parser.add_argument(
        "audio",
        help="Path ke file audio/video (wav, mp3, m4a, mp4, webm, mkv, ...)",
    )
    parser.add_argument(
        "--model-size",
        default="large-v3-turbo",
        help="Ukuran model Whisper (base, small, medium, large-v3-turbo, ...)",
    )
    parser.add_argument("--output", default="transcript.json", help="Output JSON")
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device untuk diarization dan Whisper (default: auto)",
    )
    parser.add_argument(
        "--compute-type",
        default="auto",
        choices=["auto", "int8", "int8_float16", "float16", "float32"],
        help="Tipe komputasi Whisper (default: int8 di CPU, float16 di CUDA)",
    )
    parser.add_argument(
        "--language",
        default="id",
        help="Kode bahasa transkripsi (default: id)",
    )
    parser.add_argument(
        "--diarization-model",
        default="pyannote/speaker-diarization-3.1",
        help="Model pyannote untuk diarization",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.audio):
        log(f"Error: File audio '{args.audio}' tidak ditemukan.")
        return 1

    log("=== Meeting Transcriber ===")
    log(f"Input          : {args.audio}")
    log(f"Output         : {args.output}")
    log(f"Model Whisper  : {args.model_size}")
    log(f"Model diarize  : {args.diarization_model}")
    log(f"Bahasa         : {args.language}")

    try:
        device = resolve_device(args.device)
        compute_type = resolve_compute_type(args.compute_type, device)
        log(f"Device         : {device} (compute_type: {compute_type})")

        log(f"[1/4] Decoding '{args.audio}' ke mono {SAMPLE_RATE} Hz...")
        with Heartbeat("melakukan decoding audio"):
            audio = load_audio(args.audio)
        duration = len(audio) / SAMPLE_RATE
        log(f"      Selesai decode: {duration:.1f} detik audio "
            f"({len(audio)} sample).")

        log("[2/4] Speaker diarization...")
        patch_torchaudio()
        patch_huggingface_hub()
        log(f"      Memuat pipeline '{args.diarization_model}' "
            "(mengunduh model jika belum ada)...")
        with Heartbeat("memuat pipeline diarization"):
            pipeline = load_diarization_pipeline(args.diarization_model, device)
        log("      Pipeline diarization siap. Menjalankan diarization...")
        with Heartbeat("menjalankan diarization"):
            turns = diarize(pipeline, audio)
        speakers = sorted({speaker for _, _, speaker in turns})
        log(f"      Selesai: {len(speakers)} pembicara, {len(turns)} turn.")

        log(f"[3/4] Transkripsi dengan faster-whisper ({args.model_size})...")
        from faster_whisper import WhisperModel

        with Heartbeat("memuat model Whisper"):
            model = WhisperModel(
                args.model_size, device=device, compute_type=compute_type
            )
        log("      Model Whisper siap. Mulai transkripsi...")
        with Heartbeat("mentranskrip audio"):
            words = transcribe_words(audio, model, args.language)
        log(f"      Selesai transkripsi: {len(words)} kata.")

        log("[4/4] Menempelkan kata ke pembicara dan menyusun segmen...")
        assigned = assign_speakers(words, turns)
        segments = build_segments(assigned)
        log(f"      Terbentuk {len(segments)} segmen.")

        for segment in segments:
            log(
                f"[{segment['start']:.1f}s - {segment['end']:.1f}s] "
                f"{segment['speaker_id']}: {segment['text']}"
            )

        speaker_labels = sorted(
            set(speakers) | {segment["speaker_id"] for segment in segments}
        )
        speakers_map = {
            speaker: f"Speaker #{index + 1}"
            for index, speaker in enumerate(speaker_labels)
        }

        output_data = {
            "source_audio": args.audio,
            "speakers": speakers_map,
            "segments": segments,
        }

        output_dir = os.path.dirname(os.path.abspath(args.output))
        os.makedirs(output_dir, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(output_data, handle, indent=2, ensure_ascii=False)

        log(f"Selesai! {len(segments)} segmen disimpan ke: {args.output}")
        return 0

    except KeyboardInterrupt:
        log("Dibatalkan oleh pengguna.")
        return 130
    except Exception as error:
        log(f"Error: {error}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
