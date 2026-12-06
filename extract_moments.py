import gc
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

import requests

# Automatically add pip-installed NVIDIA CUDA/cuDNN DLLs to PATH on Windows
if os.name == "nt":
    site_packages = Path(sysconfig.get_paths()["purelib"])
    cublas_bin = site_packages / "nvidia" / "cublas" / "bin"
    cudnn_bin = site_packages / "nvidia" / "cudnn" / "bin"
    extra_paths = [str(p) for p in (cublas_bin, cudnn_bin) if p.exists()]
    if extra_paths:
        os.environ["PATH"] = ";".join(extra_paths) + ";" + os.environ.get("PATH", "")

from faster_whisper import WhisperModel

# --- CONFIGURATION ---
BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "vids"          # Drop raw video files here
OUTPUT_DIR = BASE_DIR / "highlights"   # Trimmed clips and transcripts save here
VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".mkv"}

WHISPER_MODEL = "large-v3-turbo"       # Use "medium" or "small" on GPUs with <= 6GB VRAM
WHISPER_CPU_MODEL = WHISPER_MODEL      # Used when no NVIDIA GPU is found; try "small" or "base" if CPU is too slow
WHISPER_LANGUAGE = None                # None = auto-detect; set e.g. "en" to skip detection

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen3:8b"
OLLAMA_CONTEXT = 12288                 # Tokens the LLM reads per request; a 15-minute chunk of sentence lines fits
OLLAMA_THINK = False                   # Turns off hidden "thinking" on models like qwen3 (faster, cleaner JSON)
OLLAMA_TIMEOUT = 600                   # Seconds to wait for each chunk
OLLAMA_TEMPERATURE = 0.3               # Lower = more consistent answers; higher = more creative titles
OLLAMA_SEED = 42                       # Same seed + same prompt = same answer (great for comparing prompts). None = random
SAVE_LLM_LOG = False                   # True = save every prompt and AI reply to highlights/<video>_llm_log.txt

CHUNK_MINUTES = 15                     # Longer transcripts are sent to the LLM in pieces this long
CHUNK_OVERLAP_SECONDS = 30             # Pieces overlap so a moment at a boundary isn't missed
BUFFER_SECONDS = 5.0                   # Padding added before and after each clip

# --- TRANSCRIPT LINES ---
# How the transcript is split into timestamped lines. The AI can only start or end a clip
# where a line starts or ends, so smaller lines = more precise cuts.
#   "sentence" = one line per sentence, using Whisper's word-level timestamps (default).
#                Best for short moments: pets, reactions, quick notes, vintage finds, dashcams.
#   "segment"  = Whisper's own chunks, which can run anywhere from a few seconds to 2 minutes.
#                Slightly faster. Fine for long, continuous stories where precise starts matter less.
# Changing this re-transcribes your videos automatically on the next run.
TRANSCRIPT_LINES = "sentence"
PAUSE_SPLIT_SECONDS = 1.5              # "sentence" mode: also start a new line after a pause this long.
                                       #   Raise to 2.5-3 for slow or thoughtful speakers so their lines don't get chopped up.
MAX_LINE_SECONDS = 20                  # "sentence" mode: split any line that runs longer than this

# EDIT THIS: tell the AI what your footage is and who's in it (names of people, pets, places).
# Example: "Recorded on a body camera; 'I' is the wearer. Rex and Luna are my dogs. Sam is my roommate."
CONTEXT = "Recorded on a body camera; 'I' is the wearer."

# Optional hotwords: names or unusual words Whisper should spell correctly.
# Replace None with your words in quotes, e.g. WHISPER_HOTWORDS = "Rex, Luna, Sam"
# (Delete a video's _transcript.txt to re-transcribe it after changing this.)
WHISPER_HOTWORDS = None

# Customize these categories and instructions for your own use case.
# Write your instructions between the triple quotes (""") and keep both sets of them.
CUSTOM_INSTRUCTIONS = """
Extract ANY moment that falls into these categories:
1. "Stories_and_People": Meaningful conversations, personal stories, or interesting discussions with family, friends, or coworkers.
2. "Pets_and_Wildlife": Talking to pets, reacting to animal antics, or wildlife sightings.
3. "Notes_and_Finds": Thinking out loud, voice memos, identifying interesting objects, or noting reminders/prices.
4. "Action_or_Events": Unusual incidents, sudden reactions, or notable moments (useful for dashcams or security footage).
"""

# --- CLIP NOTES ---
# After cutting, each clip gets a .txt file with a title, summary, description, tags and its transcript.
# Edit the wording between the triple quotes, but keep the four keys: title, summary, description, tags.
GENERATE_CLIP_NOTES = True
NOTES_INSTRUCTIONS = """
- "title": a catchy, specific title under 70 characters (good for a YouTube video).
- "summary": 1-2 plain sentences saying what happens in the clip.
- "description": a short, friendly video description of 2-4 sentences.
- "tags": 5-10 short search tags.
"""
MAX_NOTES_CHARS = 20000                # Very long clips: only this much transcript is sent for notes

TIMESTAMP_RE = re.compile(r"^\[\s*(\d+(?:\.\d+)?)s\s*-\s*(\d+(?:\.\d+)?)s\]")


LLM_LOG = []  # Prompts and replies for the current video (saved when SAVE_LLM_LOG is True)


def context_note() -> str:
    """Recording details, placed at the top of each prompt."""
    if not (CONTEXT and CONTEXT.strip()):
        return ""
    return (
        f"ABOUT THIS RECORDING: {CONTEXT.strip()}\n"
        "Use these details to work out who is speaking and who is being spoken to. "
        "Pets and animals named here are animals, never people.\n"
    )


def context_reminder() -> str:
    """Recording details repeated right after the transcript, where small models pay the most attention."""
    if not (CONTEXT and CONTEXT.strip()):
        return ""
    return f"\nREMINDER - ABOUT THIS RECORDING: {CONTEXT.strip()}\n"


def fmt_time(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


# --- STEP 1: TRANSCRIBE ---

TRANSCRIPT_HEADER = "# Video Moment Extractor transcript | lines: "
SENTENCE_ENDINGS = (".", "?", "!", "…")


def _fmt_line(start: float, end: float, text: str) -> str:
    return f"[{start:06.1f}s - {end:06.1f}s]: {text.strip()}"


def _sentence_lines(segments) -> list:
    """Regroup Whisper's words into one line per sentence, with each line's real start and end time.

    A new line starts when a sentence ends (. ? !), after a pause of PAUSE_SPLIT_SECONDS,
    or when a line would run past MAX_LINE_SECONDS.
    """
    lines, words = [], []

    def flush():
        if words:
            text = "".join(w.word for w in words)
            if text.strip():
                lines.append(_fmt_line(words[0].start, words[-1].end, text))
            words.clear()

    for seg in segments:
        seg_words = getattr(seg, "words", None)
        if not seg_words:  # no word timings for this piece: keep Whisper's segment as one line
            flush()
            if seg.text.strip():
                lines.append(_fmt_line(seg.start, seg.end, seg.text))
            continue

        for word in seg_words:
            if words and word.start - words[-1].end >= PAUSE_SPLIT_SECONDS:
                flush()
            words.append(word)
            ends_sentence = word.word.strip().rstrip("\"')]").endswith(SENTENCE_ENDINGS)
            if ends_sentence or word.end - words[0].start >= MAX_LINE_SECONDS:
                flush()
    flush()
    return lines


def _whisper_pass(video_path: Path, model_name: str, device: str, compute_type: str) -> list:
    model = WhisperModel(model_name, device=device, compute_type=compute_type)
    try:
        segments, _ = model.transcribe(
            str(video_path),
            language=WHISPER_LANGUAGE,
            hotwords=WHISPER_HOTWORDS,
            word_timestamps=(TRANSCRIPT_LINES == "sentence"),
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=800),
        )
        if TRANSCRIPT_LINES == "sentence":
            return _sentence_lines(segments)
        return [_fmt_line(seg.start, seg.end, seg.text) for seg in segments if seg.text.strip()]
    finally:
        # Free GPU VRAM before the LLM loads in Ollama
        del model
        gc.collect()


def transcribe_video(video_path: Path) -> str:
    try:
        print(f"1. Transcribing {video_path.name} on GPU ({WHISPER_MODEL})...")
        lines = _whisper_pass(video_path, WHISPER_MODEL, "cuda", "float16")
    except (RuntimeError, ValueError) as err:
        print(f"   GPU not available ({err}).")
        print(f"   Falling back to CPU ({WHISPER_CPU_MODEL}) - this will be slower...")
        lines = _whisper_pass(video_path, WHISPER_CPU_MODEL, "cpu", "int8")
    # The first line records how lines were split, so a later change to TRANSCRIPT_LINES is noticed
    return "\n".join([TRANSCRIPT_HEADER + TRANSCRIPT_LINES] + lines)


def load_or_transcribe(video_path: Path, transcript_file: Path) -> str:
    """Reuse a saved transcript if it was made with the current TRANSCRIPT_LINES setting."""
    if transcript_file.exists():
        transcript = transcript_file.read_text(encoding="utf-8")
        first_line = transcript.split("\n", 1)[0]
        saved_mode = first_line[len(TRANSCRIPT_HEADER):].strip() if first_line.startswith(TRANSCRIPT_HEADER) else "segment"
        if saved_mode == TRANSCRIPT_LINES:
            # Delete this file to re-transcribe after changing other Whisper settings
            print(f"1. Loaded saved transcript from {transcript_file.name}")
            return transcript
        print(f"1. Saved transcript uses '{saved_mode}' lines; re-transcribing for '{TRANSCRIPT_LINES}' lines...")

    transcript = transcribe_video(video_path)
    transcript_file.write_text(transcript, encoding="utf-8")
    return transcript


# --- STEP 2: FIND MOMENTS ---

def parse_transcript(transcript: str) -> list:
    """Turn transcript text into a list of (start, end, line) entries."""
    entries = []
    for raw in transcript.splitlines():
        line = raw.strip()
        if not line:
            continue
        match = TIMESTAMP_RE.match(line)
        if match:
            entries.append((float(match.group(1)), float(match.group(2)), line))
        elif entries:  # stray line without a timestamp: attach to the previous one
            s, e, prev = entries[-1]
            entries[-1] = (s, e, f"{prev} {line}")
    return entries


def ask_ollama(prompt: str, label: str):
    """Send a prompt to Ollama and return the parsed JSON, or None if it failed."""
    options = {"num_ctx": OLLAMA_CONTEXT, "temperature": OLLAMA_TEMPERATURE}
    if OLLAMA_SEED is not None:
        options["seed"] = OLLAMA_SEED
    LLM_LOG.append(f"===== PROMPT: {label} =====\n{prompt}")

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "format": "json",
                "think": OLLAMA_THINK,
                "stream": False,
                "options": options,
            },
            timeout=OLLAMA_TIMEOUT,
        )
    except requests.exceptions.ConnectionError:
        sys.exit(f"\nCould not reach Ollama at {OLLAMA_URL}. Is Ollama running?")
    except requests.exceptions.Timeout:
        print(f"   Skipped {label}: {OLLAMA_MODEL} took longer than {OLLAMA_TIMEOUT}s.")
        return None

    if response.status_code == 404:
        sys.exit(f"\nOllama doesn't have '{OLLAMA_MODEL}'. Run: ollama pull {OLLAMA_MODEL}")
    if not response.ok:
        print(f"   Skipped {label}: Ollama error {response.status_code}: {response.text[:200]}")
        return None

    raw_text = response.json().get("response", "").strip()
    LLM_LOG.append(f"===== REPLY: {label} =====\n{raw_text}")
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        print(f"   Skipped {label}: the model did not return valid JSON.")
        return None


def split_into_chunks(transcript: str) -> list:
    """Split a timestamped transcript into overlapping ~CHUNK_MINUTES pieces."""
    entries = parse_transcript(transcript)
    if not entries:
        return []

    window = CHUNK_MINUTES * 60
    step = max(window - CHUNK_OVERLAP_SECONDS, 60)
    last_start = entries[-1][0]

    chunks = []
    covered_until = -1.0  # start time of the last line already sent
    chunk_start = 0.0
    while chunk_start <= last_start:
        picked = [en for en in entries if chunk_start <= en[0] < chunk_start + window]
        # Skip pieces that contain nothing new (only overlap from the previous piece)
        if picked and picked[-1][0] > covered_until:
            chunks.append({
                "start": picked[0][0],
                "end": max(en[1] for en in picked),
                "text": "\n".join(en[2] for en in picked),
                "entries": picked,
            })
            covered_until = picked[-1][0]
        chunk_start += step
    return chunks


def clean_moments(raw_moments: list, lo: float, hi: float, entries: list = ()) -> list:
    """Drop moments without usable timestamps and keep times inside this chunk."""
    cleaned = []
    for m in raw_moments:
        if not isinstance(m, dict):
            continue
        try:
            start = float(m["start_sec"])
            end = float(m["end_sec"])
        except (KeyError, TypeError, ValueError):
            continue
        start, end = max(start, lo), min(end, hi)
        if end <= start:
            # The AI gave a zero-length moment (start = end): stretch it to the end of that line
            line_ends = [e for s, e, _ in entries if s <= start < e or s == start]
            if line_ends:
                end = min(max(line_ends), hi)
        if end >= start:
            cleaned.append({
                "category": str(m.get("category", "Moment")),
                "title": str(m.get("title", "Clip")),
                "start_sec": start,
                "end_sec": end,
            })
    return cleaned


def find_moments_in_chunk(chunk: dict, part: int, total: int) -> list:
    print(f"2. [{part}/{total}] Sending {fmt_time(chunk['start'])}-{fmt_time(chunk['end'])} "
          f"to {OLLAMA_MODEL}...")

    section_note = (
        f"This is section {part} of {total} of a longer recording, covering "
        f"{fmt_time(chunk['start'])} to {fmt_time(chunk['end'])}. "
        "Only use timestamps that appear in this section.\n"
        if total > 1 else ""
    )

    prompt = f"""You are reviewing a timestamped transcript from a continuous video recording.
{context_note()}{section_note}{CUSTOM_INSTRUCTIONS}

STRICT RULES:
- Ignore standalone background TV, radio, commercials, and long stretches of silence when the wearer is not actively engaged.
- Choose the category by who or what the moment is really about, using the recording details above.
- Keep timestamps tight and accurate: start `start_sec` when the relevant moment begins and end `end_sec` when it finishes.
- A moment usually spans several transcript lines. Keep a whole story, conversation, or interaction together as ONE moment, from its first line to its last.
- Do NOT bundle long silent walks between two separate events into a single clip—split them into separate items instead.
- Return ONLY a valid JSON object with a "moments" array using this exact schema:
  {{"moments": [{{"category": "Category_Name", "title": "Short_Title", "start_sec": 12.5, "end_sec": 45.0}}]}}
- "category" must be one of the category names listed above.
- If no relevant moments appear, return {{"moments": []}}.

TRANSCRIPT:
{chunk['text']}
{context_reminder()}"""

    data = ask_ollama(prompt, f"section {part}")
    if isinstance(data, dict):
        data = next((v for v in data.values() if isinstance(v, list)), [])
    if not isinstance(data, list):
        return []

    return clean_moments(data, chunk["start"], chunk["end"], chunk.get("entries", []))


def find_moments_with_llm(transcript: str) -> list:
    chunks = split_into_chunks(transcript)
    moments = []
    for part, chunk in enumerate(chunks, start=1):
        moments.extend(find_moments_in_chunk(chunk, part, len(chunks)))
    return moments


# --- STEP 3: MERGE AND CUT ---

def merge_overlapping_moments(moments: list) -> list:
    if not moments:
        return []

    buffered = []
    for m in moments:
        buffered.append({
            "category": m["category"],
            "title": m["title"],
            "start_sec": max(0.0, m["start_sec"] - BUFFER_SECONDS),
            "end_sec": m["end_sec"] + BUFFER_SECONDS,
        })

    buffered.sort(key=lambda x: x["start_sec"])
    merged = [buffered[0]]

    for current in buffered[1:]:
        prev = merged[-1]
        if current["start_sec"] <= prev["end_sec"]:
            prev["end_sec"] = max(prev["end_sec"], current["end_sec"])
            if current["category"] not in prev["category"]:
                prev["category"] = f"{prev['category']}_{current['category']}"
        else:
            merged.append(current)

    return merged


def cut_clips_with_ffmpeg(video_path: Path, moments: list) -> list:
    """Cut each moment into its own file. Returns (moment, clip_path) for each clip saved."""
    print(f"3. Cutting {len(moments)} highlight clip(s) with FFmpeg...")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    saved = []

    for idx, moment in enumerate(moments, start=1):
        safe_cat = "".join(c if c.isalnum() or c in "-_" else "_" for c in moment["category"])
        safe_title = "".join(c if c.isalnum() or c in "-_" else "_" for c in moment["title"])

        out_name = f"{video_path.stem}_{idx:02d}_{safe_cat}_{safe_title}{video_path.suffix}"
        out_path = OUTPUT_DIR / out_name

        cmd = [
            "ffmpeg",
            "-y",
            "-ss", f"{moment['start_sec']:.2f}",
            "-to", f"{moment['end_sec']:.2f}",
            "-i", str(video_path),
            "-c", "copy",
            str(out_path),
        ]
        result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if result.returncode != 0:
            last_line = (result.stderr.strip().splitlines() or ["unknown error"])[-1]
            print(f"   FFmpeg failed on clip {idx}: {last_line}")
            continue
        print(f"   Saved: {out_path.name} ({fmt_time(moment['start_sec'])} -> {fmt_time(moment['end_sec'])})")
        saved.append((moment, out_path))

    return saved


# --- STEP 4: CLIP NOTES ---

def _as_text(value) -> str:
    if isinstance(value, list):
        return " ".join(str(v) for v in value)
    return str(value or "").strip()


def _as_tags(value) -> str:
    if isinstance(value, str):
        value = value.split(",")
    if not isinstance(value, list):
        return ""
    tags = [str(t).strip().lstrip("#").strip() for t in value]
    return ", ".join(t for t in tags if t)


def write_clip_notes(video_path: Path, saved_clips: list, transcript: str):
    """Write a title, summary, description, tags and transcript for each clip."""
    print(f"4. Writing notes for {len(saved_clips)} clip(s) with {OLLAMA_MODEL}...")
    entries = parse_transcript(transcript)
    index_lines = [f"Highlights from {video_path.name}", ""]

    for idx, (moment, clip_path) in enumerate(saved_clips, start=1):
        lo, hi = moment["start_sec"], moment["end_sec"]
        # Lines that are mostly inside the clip (their midpoint falls within it), so a sentence
        # that only grazes the start or end doesn't color the notes
        clip_lines = [line for s, e, line in entries if lo <= (s + e) / 2 <= hi]
        if not clip_lines:  # very short clip inside one long line
            clip_lines = [line for s, e, line in entries if s < hi and e > lo]
        clip_text = "\n".join(clip_lines)

        prompt = f"""You are writing notes for a short video clip, based on its timestamped transcript.
{context_note()}An earlier step tagged this clip "{moment['category']}". That tag is only a rough guess and may be wrong.
Return ONLY a valid JSON object with these keys:
{NOTES_INSTRUCTIONS}
Describe ONLY what happens in this clip's transcript. Use the recording details just to understand who is who;
do not repeat facts from them as if they happened in this clip. Do not invent sounds, actions, or details.

TRANSCRIPT:
{clip_text[:MAX_NOTES_CHARS]}
{context_reminder()}"""
        data = ask_ollama(prompt, f"notes for clip {idx}") if clip_text else None
        if not isinstance(data, dict):
            data = {}

        title = _as_text(data.get("title")) or moment["title"].replace("_", " ")
        summary = _as_text(data.get("summary"))
        description = _as_text(data.get("description"))
        tags = _as_tags(data.get("tags"))
        time_range = f"{fmt_time(lo)} - {fmt_time(hi)} in {video_path.name}"

        notes = (
            f"Title: {title}\n"
            f"Clip: {clip_path.name}\n"
            f"Source: {time_range}\n"
            f"Category: {moment['category']}\n\n"
            f"Summary:\n{summary}\n\n"
            f"Description:\n{description}\n\n"
            f"Tags: {tags}\n\n"
            f"Transcript:\n{clip_text}\n"
        )
        notes_path = clip_path.with_suffix(".txt")
        notes_path.write_text(notes, encoding="utf-8")
        print(f"   Notes: {notes_path.name}  \"{title}\"")

        index_lines += [f"{idx:02d}. {title}", f"    {clip_path.name} ({time_range})"]
        if summary:
            index_lines.append(f"    {summary}")
        index_lines.append("")

    index_path = OUTPUT_DIR / f"{video_path.stem}_highlights.txt"
    index_path.write_text("\n".join(index_lines), encoding="utf-8")
    print(f"   Overview: {index_path.name}")


def main():
    if shutil.which("ffmpeg") is None:
        sys.exit(
            "FFmpeg not found. Install it, then reopen your terminal:\n"
            "  Windows: winget install Gyan.FFmpeg\n"
            "  Mac:     brew install ffmpeg\n"
            "  Linux:   sudo apt install ffmpeg"
        )

    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    videos = sorted(p for p in INPUT_DIR.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS)
    if not videos:
        print(f"No video files ({', '.join(sorted(VIDEO_EXTENSIONS))}) found in {INPUT_DIR}")
        return

    for video_path in videos:
        print(f"\n=== Processing {video_path.name} ===")
        transcript_file = OUTPUT_DIR / f"{video_path.stem}_transcript.txt"
        LLM_LOG.clear()

        try:
            transcript = load_or_transcribe(video_path, transcript_file)

            if not parse_transcript(transcript):
                print("   No speech found in this video.")
                continue

            merged_moments = merge_overlapping_moments(find_moments_with_llm(transcript))

            if not merged_moments:
                print("   No relevant moments detected in this video.")
                continue

            saved_clips = cut_clips_with_ffmpeg(video_path, merged_moments)

            if GENERATE_CLIP_NOTES and saved_clips:
                write_clip_notes(video_path, saved_clips, transcript)
        except Exception as err:  # keep going with the next video
            print(f"   Error processing {video_path.name}: {err}")
        finally:
            if SAVE_LLM_LOG and LLM_LOG:
                log_path = OUTPUT_DIR / f"{video_path.stem}_llm_log.txt"
                log_path.write_text("\n\n".join(LLM_LOG), encoding="utf-8")
                print(f"   AI log: {log_path.name}")


if __name__ == "__main__":
    main()
