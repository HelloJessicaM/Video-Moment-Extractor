# Video Moment Extractor 🎥✂️

A completely local, zero-subscription Python tool that transcribes long raw videos and automatically cuts out only the moments you care about, based on instructions you write in plain English.

Built as an open-source alternative to AI wearable cameras that charge monthly fees. If you already own a computer (or want to rent cheap on-demand GPU time), you shouldn't have to pay a subscription to find the highlights in your own footage. Your video never leaves your machine.

## How It Works

1. **Transcribe (`faster-whisper`):** Turns the speech in your `.mp4`, `.mov`, `.m4v` or `.mkv` files into a timestamped transcript with one line per sentence, using word-level timestamps, so clips can start right where a moment begins. Voice Activity Detection skips silence and dead air. Runs on an NVIDIA GPU, and falls back to the CPU automatically if no GPU is available.
2. **Find moments (`Ollama` + a local LLM):** A local model such as `qwen3:8b` reads the transcript using your custom instructions and returns the start and end time of every matching moment. Recordings longer than 15 minutes are sent in overlapping 15-minute sections, so even multi-hour footage is read in full.
3. **Cut clips (`FFmpeg`):** Adds a few seconds of padding to each moment, merges moments that overlap, and saves each one as its own clip without re-encoding.
4. **Write clip notes:** For every clip, the local model writes a title, a short summary, a video description and comma-separated tags. These are saved in a `.txt` file next to the clip, along with the clip's transcript. Each video also gets an overview file listing all its clips.

## Use Cases

* **Body cams and lifelogging:** Pull pet antics, family stories or spoken notes out of hours of everyday footage.
* **Dashcams:** Find the moment something happened without scrubbing through hours of highway.
* **Home security cameras:** Pull out conversations or events where someone is talking.
* **Creators and researchers:** Chop long raw recordings into usable clips by topic.

---

## Prerequisites

1. **Python 3.10+**
2. **Ollama**, installed and running ([ollama.com](https://ollama.com)), with a model downloaded:
   ```bash
   ollama pull qwen3:8b
   ```
3. **FFmpeg**, installed and on your system PATH:
   * **Windows (PowerShell):** `winget install Gyan.FFmpeg`, then close and reopen PowerShell.
   * **Mac:** `brew install ffmpeg`
   * **Linux:** `sudo apt install ffmpeg`

## Installation

1. Download or clone this repository:
   ```bash
   git clone https://github.com/HelloJessicaM/Video-Moment-Extractor.git
   cd Video-Moment-Extractor
   ```
2. Install the Python libraries:
   ```bash
   pip install faster-whisper requests
   ```
3. **Windows with an NVIDIA GPU only:** install NVIDIA's CUDA libraries:
   ```powershell
   pip install nvidia-cublas-cu12 nvidia-cudnn-cu12==9.*
   ```
   The script finds these automatically, so there is no PATH to set.

Mac users and computers without an NVIDIA GPU can skip step 3. Transcription will run on the CPU instead (see *Running without a GPU* below).

---

## Usage

1. Run the script once to create the folders:
   ```bash
   python extract_moments.py
   ```
2. Put your videos in the `vids/` folder.
3. Open `extract_moments.py` and edit two settings near the top:
   * **`CONTEXT`**: who and what is in your footage. **You should always edit this.** See *Describe Your Recording*.
   * **`CUSTOM_INSTRUCTIONS`**: the kinds of moments you want. See *Writing Your Instructions*.
4. Run it again:
   ```bash
   python extract_moments.py
   ```
5. Your results appear in the `highlights/` folder:

| File | What's in it |
|---|---|
| `trip_03_Pets_and_Wildlife_Dog_Steals_Sock.mp4` | The clip itself |
| `trip_03_Pets_and_Wildlife_Dog_Steals_Sock.txt` | Title, summary, description, tags and transcript for that clip |
| `trip_highlights.txt` | An overview of every clip from that video, with titles and summaries |
| `trip_transcript.txt` | The full timestamped transcript of the original video |

A clip's notes file looks like this:

```text
Title: Dog Steals a Sock Mid-Laundry
Clip: trip_03_Pets_and_Wildlife_Dog_Steals_Sock.mp4
Source: 12:05 - 13:40 in trip.mp4
Category: Pets_and_Wildlife

Summary:
The dog grabs a sock from the laundry basket and leads a chase around the kitchen.

Description:
Laundry day gets interrupted...

Tags: dog, funny pets, laundry, sock thief, dog chase

Transcript:
[0730.2s - 0734.0s]: Hey! Hey, give that back...
```

## Describe Your Recording (Edit This First!)

The AI only sees a transcript. It can't see who is talking, who is being talked *to*, or whether "Misha" is a person, a dog or a cockatoo. `CONTEXT` fills that gap, and it's sent along with every prompt. The default is only a starting point:

```python
CONTEXT = "Recorded on a body camera; 'I' is the wearer."
```

Add the names of the people, pets and places that come up in your footage, and what kind of recording it is. A few sentences is enough:

```python
# Body cam at home
CONTEXT = "Recorded on a body camera; 'I' is the wearer. Rex and Luna are my dogs. Sam is my roommate."

# Dashcam
CONTEXT = "Recorded on a car dashcam. 'I' is the driver. Any other voice is a passenger or comes from the radio."

# Interviews
CONTEXT = "Recorded during family oral-history interviews. 'I' am asking the questions; Grandma Rose is telling the stories."
```

**Why it matters:** in testing, a clip of the wearer saying goodnight to her cockatoos was filed under *Stories_and_People* and summarized as "affectionate goodbyes between Misha and others." From the transcript alone, the model had no way to know Misha was a bird. `CONTEXT` is placed at the start of every prompt and repeated right after the transcript, where small models pay the most attention.

**If a pet talks**, say so, and give a few of the words it says, for example: *"Misha says 'hello' and 'hi Misha'."* Whisper writes down a talking bird's words as if a person said them.

**Names spelled wrong in the transcript?** Add them to `WHISPER_HOTWORDS` (for example `WHISPER_HOTWORDS = "Misha, Boo, Sara"`) so Whisper is more likely to spell them right. Then delete that video's `_transcript.txt` so it gets transcribed again. Hotwords make a spelling more likely but can't force it ("Sarah" may still beat "Sara"). You can also fix names by hand in the `_transcript.txt` file. Your edits are kept and reused on every run unless you change `TRANSCRIPT_LINES`.

## Writing Your Instructions

The included example categories are a starting point:

```python
CUSTOM_INSTRUCTIONS = """
Extract ANY moment that falls into these categories:
1. "Stories_and_People": Meaningful conversations, personal stories, or interesting discussions with family, friends, or coworkers.
2. "Pets_and_Wildlife": Talking to pets, reacting to animal antics, or wildlife sightings.
3. "Notes_and_Finds": Thinking out loud, voice memos, identifying interesting objects, or noting reminders/prices.
4. "Action_or_Events": Unusual incidents, sudden reactions, or notable moments (useful for dashcams or security footage).
"""
```

Tips:
* **Be generous about what counts.** Small models tend to skip anything that sounds like small talk. If it's missing moments, say so directly, for example "include any time I am talking to my pets, even baby talk" or "include me thinking out loud."
* **Name the things you care about.** Pet names, people's names, places and topics give the model something concrete to look for.
* **Test prompts quickly.** Each video's transcript is saved, so re-running after a prompt change skips transcription and only redoes the AI and cutting steps.
* **Compare prompts fairly.** Language models answer a little differently every run. `OLLAMA_SEED` (on by default) makes the same prompt give the same answer, so any change you see comes from your edit and not from chance. Move or delete the old clips and `.txt` files from `highlights/` before re-running so results don't get mixed up.
* **See exactly what the AI saw.** Set `SAVE_LLM_LOG = True` to save every prompt and reply. It's the quickest way to check that your `CONTEXT` and instructions came through, and to spot what the model got wrong.

### Customizing the clip notes

Edit `NOTES_INSTRUCTIONS` to change what gets written for each clip. Keep the four keys (`title`, `summary`, `description`, `tags`) and change the wording, for example:

```python
NOTES_INSTRUCTIONS = """
- "title": a punchy Instagram Reel caption under 50 characters.
- "summary": one sentence for my own records.
- "description": 2 sentences in a warm, playful voice, ending with a question for viewers.
- "tags": 8-12 hashtag-style tags without the # symbol.
"""
```

The notes are written from the clip's transcript only, so they describe what was *said*, not what was on screen. Set `GENERATE_CLIP_NOTES = False` to skip this step.

---

## Transcript Lines: Precise Cuts vs. Long Stories

The AI picks clips by reading the timestamped transcript, so **a clip can only start or end where a transcript line starts or ends.** That makes how the transcript is split into lines one of the biggest factors in how tight your clips are.

By default (`TRANSCRIPT_LINES = "sentence"`), Whisper times every word and the script groups the words into one line per sentence:

```text
[0143.1s - 0147.0s]: And it extracts stories, extract instructions, extract moments.
[0151.2s - 0152.6s]: So, Misha, Rillo.
[0206.2s - 0207.1s]: Good bird?
```

With `TRANSCRIPT_LINES = "segment"`, you get Whisper's own chunks instead. These can run up to two minutes and mix unrelated talk together:

```text
[0143.1s - 0263.8s]: And it extracts stories, extract instructions, extract moments. So, Misha, Rillo. Good bird? ...
```

In that example, a clip of saying goodnight to the birds can't start at "So, Misha." It has to start at the beginning of the whole chunk, which includes the talk about code. Sentence lines fix that.

### The three settings

| Setting | Default | What it does |
|---|---|---|
| `TRANSCRIPT_LINES` | `"sentence"` | `"sentence"` = one line per sentence (precise cuts). `"segment"` = Whisper's chunks (the original behavior, slightly faster) |
| `PAUSE_SPLIT_SECONDS` | `1.5` | Start a new line after a pause this long, even mid-sentence |
| `MAX_LINE_SECONDS` | `20` | Split any line that runs longer than this, for run-on speech without punctuation |

The last two only apply in `"sentence"` mode. If you change `TRANSCRIPT_LINES`, the script re-transcribes your videos automatically on the next run. The first line of each `_transcript.txt` records which mode made it.

### Suggested settings by project

| Project | `TRANSCRIPT_LINES` | `PAUSE_SPLIT_SECONDS` | Why |
|---|---|---|---|
| Pet clips, funny reactions | `"sentence"` | `1.5` | Short moments need clean starts and stops |
| Notes to self, reminders | `"sentence"` | `1.5` | Each thought becomes its own findable line |
| Vintage finds, items, prices | `"sentence"` | `1.5`–`2` | Clips start right when you pick something up and describe it |
| Dashcam incidents | `"sentence"` | `1` | Sudden events happen fast |
| Meetings, promises | `"sentence"` | `2` | Keeps each commitment on its own line |
| Family stories, oral history | `"sentence"` or `"segment"` | `2.5`–`3` | Storytellers pause to think. A longer pause setting keeps their sentences whole. `"segment"` is fine if you only want whole stories and precise starts don't matter |

**If one long story gets chopped into several small clips:** raise `PAUSE_SPLIT_SECONDS`, raise `BUFFER_SECONDS` (clips closer together than twice the buffer merge into one), or add to `CUSTOM_INSTRUCTIONS`: *"Keep each story together as one moment from start to finish, even if there are pauses."*

**To turn word-level timestamps off completely**, set `TRANSCRIPT_LINES = "segment"`. Everything else works the same, with Whisper's original chunks.

---

## Recipes: Tailoring It to Your Footage

The defaults are generic on purpose. You'll get much better clips and notes by adjusting three settings to your own situation:

* **`CONTEXT`**: who and what is in the footage.
* **`CUSTOM_INSTRUCTIONS`**: which moments to keep.
* **`NOTES_INSTRUCTIONS`**: how the notes should read.

Copy a recipe below, swap in your own names and details, and change it from there.

### Pet videos for YouTube (written in first person)

```python
CONTEXT = "Recorded on a body camera; 'I' is the wearer and the channel owner. Kiwi and Mango are my pet cockatoos. Kiwi says 'hello' and 'pretty bird'."

CUSTOM_INSTRUCTIONS = """
Extract ANY moment that falls into these categories:
1. "Bird_Moments": Talking to, playing with, or reacting to my birds, or the birds talking or making noise.
2. "Bird_Care": Feeding, cleaning, vet visits, or explaining how I care for them.
"""

NOTES_INSTRUCTIONS = """
- "title": a cute, curiosity-sparking YouTube title under 70 characters that names the bird.
- "summary": 1-2 plain sentences for my own records.
- "description": 3-4 sentences written in first person, as me talking to my viewers (use "I" and "my birds"). Warm and playful, ending with a question for viewers. Never mention the camera, the transcript, or "the wearer".
- "tags": 8-12 short search tags.
"""
```

### Family stories and oral history

```python
CONTEXT = "Recorded during conversations with my grandmother, Rose, at home. 'I' am asking the questions; Rose tells most of the stories. She grew up in Ohio and moved to Chicago in 1962."

PAUSE_SPLIT_SECONDS = 3     # Rose pauses to think mid-story; don't chop her sentences apart

CUSTOM_INSTRUCTIONS = """
Extract ANY moment that falls into these categories:
1. "Family_Stories": Rose telling stories about her life, relatives, places she lived, or historical events she lived through.
2. "Recipes_and_Traditions": Recipes, holidays, family sayings, or how things used to be done.
"""

NOTES_INSTRUCTIONS = """
- "title": a clear archive title naming the main person, place and era, e.g. "Rose on Moving to Chicago, 1962".
- "summary": 2-3 sentences in third person for a family archive.
- "description": a list of every person, place, and date mentioned in the clip.
- "tags": names, places, and decades mentioned.
"""
```

### Dashcam

```python
CONTEXT = "Recorded on a car dashcam. 'I' am the driver. Other voices are passengers, phone calls, or the radio."

CUSTOM_INSTRUCTIONS = """
Extract ANY moment that falls into these categories:
1. "Incident": Collisions, near misses, sudden braking, honking, or the driver reacting with alarm or anger.
2. "Police_Stop": Any conversation with a police officer, or mentions of a license, registration, or being pulled over.
"""

NOTES_INSTRUCTIONS = """
- "title": a short, factual label such as "Near miss at intersection".
- "summary": what happened, in order, stated plainly.
- "description": any details said out loud that could matter later (street names, times, plate numbers, what each person said). No opinions.
- "tags": short keywords for searching later.
"""
```

### Meetings and promises

```python
CONTEXT = "Recorded during work meetings. 'I' am Jordan. Regular attendees: Priya (my manager) and Sam (designer)."

CUSTOM_INSTRUCTIONS = """
Extract ANY moment that falls into these categories:
1. "Commitments": Anyone promising to do something or agreeing to a deadline.
2. "Decisions": The group deciding something or changing a plan.
"""

NOTES_INSTRUCTIONS = """
- "title": the topic being discussed.
- "summary": who committed to what, and by when.
- "description": decisions made and any open questions.
- "tags": project names and people involved.
"""
```

### Prompt-tuning tips

* **Say whose voice to write in.** Small models default to third person ("The wearer talks to..."). If you want first person, say so outright: *"written in first person, as me talking to my viewers."* For an archive or log, ask for third person.
* **Say what to leave out.** If notes mention "the camera," "the transcript" or "the wearer," add *"Never mention the camera, the transcript, or 'the wearer'."*
* **Name the platform and length.** "YouTube title under 70 characters" or "Instagram caption under 150 characters" gets closer results than "a good title."
* **Keep the four note keys** (`title`, `summary`, `description`, `tags`), even if you use them for something else, like the list of names and places in the family-history recipe.
* **Change one thing at a time.** Keep `OLLAMA_SEED` set, turn on `SAVE_LLM_LOG`, and compare the log before and after each edit.
* **If the model ignores a rule,** make it more specific, or move the key fact into `CONTEXT`. `CONTEXT` is repeated right after the transcript, where small models pay the most attention.

## Settings

All settings are at the top of `extract_moments.py`.

| Setting | Default | What it does |
|---|---|---|
| `CONTEXT` | `"Recorded on a body camera; 'I' is the wearer."` | **Edit this.** Who and what is in your footage (see *Describe Your Recording*) |
| `WHISPER_HOTWORDS` | `None` | Names or unusual words Whisper should spell correctly, e.g. `"Misha, Boo, Sara"` |
| `CUSTOM_INSTRUCTIONS` | 4 example categories | The kinds of moments to find (see *Writing Your Instructions*) |
| `INPUT_DIR` / `OUTPUT_DIR` | `vids` / `highlights` | Where videos are read from and clips are saved |
| `WHISPER_MODEL` | `large-v3-turbo` | Speech model on the GPU. Use `medium` or `small` on GPUs with 6GB VRAM or less |
| `WHISPER_CPU_MODEL` | same as above | Speech model used when no GPU is found. Try `small` or `base` if it's too slow |
| `WHISPER_LANGUAGE` | `None` (auto-detect) | Set to `"en"` (or another language code) to skip detection. Helps when a video opens with TV or background noise |
| `OLLAMA_MODEL` | `qwen3:8b` | Any model you've pulled in Ollama |
| `OLLAMA_CONTEXT` | `12288` | How much text the model reads per request. Raise it if you make `CHUNK_MINUTES` much longer; lower it (e.g. `8192`) on GPUs with 8GB or less |
| `OLLAMA_THINK` | `False` | Turns off hidden reasoning on "thinking" models like qwen3, which makes them faster and their JSON cleaner |
| `OLLAMA_TEMPERATURE` | `0.3` | Lower = more consistent answers; higher = more creative titles and descriptions |
| `OLLAMA_SEED` | `42` | With the same seed and prompt, the model gives the same answer every run. Set to `None` for variety |
| `SAVE_LLM_LOG` | `False` | Set to `True` to save every prompt and AI reply to `highlights/<video>_llm_log.txt` |
| `CHUNK_MINUTES` | `15` | Longer transcripts are sent to the model in pieces this long |
| `CHUNK_OVERLAP_SECONDS` | `30` | Overlap between pieces, so a moment at a boundary isn't missed |
| `BUFFER_SECONDS` | `5.0` | Padding added before and after each clip. Lower it to cut more dead air |
| `TRANSCRIPT_LINES` | `"sentence"` | One line per sentence for precise cuts, or `"segment"` for Whisper's chunks (see *Transcript Lines*) |
| `PAUSE_SPLIT_SECONDS` | `1.5` | Sentence mode: start a new line after a pause this long |
| `MAX_LINE_SECONDS` | `20` | Sentence mode: split lines longer than this |
| `GENERATE_CLIP_NOTES` | `True` | Write a title, summary, description and tags for each clip |
| `NOTES_INSTRUCTIONS` | YouTube-style | What the model writes for each clip (see *Customizing the clip notes*) |
| `MAX_NOTES_CHARS` | `20000` | For very long clips, only this much transcript is sent when writing notes |

## Running without a GPU

If no NVIDIA GPU is available, the script prints a note and transcribes on the CPU. This works on Mac, Linux and Windows. It is noticeably slower, especially with `large-v3-turbo`. Set `WHISPER_CPU_MODEL = "small"` for a big speed-up with somewhat lower accuracy. Ollama runs the AI step on whatever hardware it supports, including Apple Silicon.

---

## Troubleshooting

**`RuntimeError: Library cublas64_12.dll is not found or cannot be loaded`**
On Windows with an NVIDIA GPU, run `pip install nvidia-cublas-cu12 nvidia-cudnn-cu12==9.*`. The script falls back to the CPU in the meantime. If the error continues after installing, add the folders to PowerShell's PATH for that session, then run the script. Change `Python310` to match your Python version:
```powershell
$env:PATH += ";$env:LOCALAPPDATA\Programs\Python\Python310\Lib\site-packages\nvidia\cublas\bin;$env:LOCALAPPDATA\Programs\Python\Python310\Lib\site-packages\nvidia\cudnn\bin"
python extract_moments.py
```

**`FFmpeg not found`**
Install FFmpeg (see Prerequisites), then close and reopen your terminal so it picks up the new PATH.

**`Could not reach Ollama`**
Start Ollama. On Windows, check for its icon in the system tray. Otherwise run `ollama serve` in a separate terminal.

**`Ollama doesn't have 'qwen3:8b'`**
Run `ollama pull qwen3:8b`, or change `OLLAMA_MODEL` to a model you already have (`ollama list` shows them).

**`can't open file 'extract_moments.py'` (Windows)**
Notepad may have saved it as `extract_moments.py.txt`. Run `dir` to check, then rename it:
```powershell
ren extract_moments.py.txt extract_moments.py
```
Next time, in Notepad's *Save As* window, set *Save as type* to *All Files (\*.\*)*.

**"No relevant moments detected"**
Open the video's `_transcript.txt` in `highlights/` and check that the speech was transcribed. If it was, loosen `CUSTOM_INSTRUCTIONS` (see *Writing Your Instructions*).

**Clips land in the wrong category, or summaries get people and pets mixed up**
Add more detail to `CONTEXT`: names, who is a person and who is a pet, and what kind of recording it is (see *Describe Your Recording*).

**The AI step times out or is very slow**
The model may be too large for your GPU's memory, so it spills into system RAM. Try a smaller model like `qwen3:8b` or `qwen3:4b`.

**Changed a Whisper setting but nothing changed**
Transcripts are saved and reused. Delete the video's `_transcript.txt` from `highlights/` to transcribe it again. (Changing `TRANSCRIPT_LINES` re-transcribes automatically.)

**Clips start with unrelated talk, or notes mention things from before the clip**
Check that `TRANSCRIPT_LINES = "sentence"` and look at the first line of the `_transcript.txt`. If it says `segment`, or has no header line, it's an older transcript, and the next run will redo it in sentence mode.

**Notes describe things that didn't happen in the clip**
Keep `CONTEXT` to background facts (who's who, what kind of recording). The notes step is told not to repeat those facts as events, but small models sometimes slip. A line like "Misha says 'hello'" in `CONTEXT` can turn into "Misha said hello!" in a clip where he didn't. Lowering `OLLAMA_TEMPERATURE` also helps.

**Clips start a second or two early**
Clips are cut without re-encoding, which is fast and lossless, so each cut starts at the nearest keyframe. The padding from `BUFFER_SECONDS` keeps this from cutting off any words.

---

## Hardware Notes

* Developed and tested on an **RTX 4070 (12GB VRAM)** with `large-v3-turbo` and `qwen3:8b`.
* `qwen3:8b` is about a 5GB download and runs on many mid-range GPUs. On cards with less memory, use a smaller Whisper model (`medium` or `small`) and a smaller LLM.
* No GPU? It runs on the CPU, more slowly. You can also rent an on-demand cloud GPU for a few cents per hour of footage.

## Roadmap

Ideas planned for future versions:
* **Keyword triggers:** a spoken word or phrase (like a pet's name or a private "safe word") that always saves a set amount of video before and after it, with no AI guesswork.
* **Start and stop phrases:** say "okay, recording now" and "okay, we're done here" to trim intros and outros automatically.
* **Length presets:** targets like "3.5–5 minutes for YouTube" or "90 seconds max for Reels and Shorts."
* **Music handling:** skip music and songs, but keep a clip when unsure.

Suggestions and pull requests are welcome.

## Responsible Use

Laws about recording conversations vary by place, and some require everyone's consent. Let people know when you're recording them.

## License

Released under [The Unlicense](https://unlicense.org): this is free and unencumbered software released into the public domain. Use it, modify it, share it, build on it, even sell it. No permission needed.

Credit or a shout-out is appreciated (but not required) if you love it, use it, or build something cool on top of it. Questions and ideas are welcome in the Issues tab.
