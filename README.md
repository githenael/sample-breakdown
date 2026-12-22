# sample-breakdown

Turn a sample flip into an animated breakdown video. It plays the original, the isolated vocal, the pitched vocal and then your song, lighting up each slice of the original as your chops hit.

It can also work out the chops for you: which part of the original each bar uses, how far it was pitched and how fast it plays.

## Install

You need Python 3.10+ and [ffmpeg](https://ffmpeg.org).

```bash
git clone https://github.com/githenael/sample-breakdown
cd sample-breakdown
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Use it

Put each video in its own folder, such as `projects/my-song/`. Git ignores `projects/` and all audio and video, so unreleased music stays off GitHub.

**1. Isolate the vocals in both tracks.** Skip this if you have stems. The first run downloads a model of about 67 MB. It runs on the CPU and takes a few minutes per song.

```bash
python -m sample_breakdown separate original.wav projects/my-song/original_vocals.wav
python -m sample_breakdown separate beat.wav projects/my-song/beat_vocals.wav
```

**2. Detect the chops.** Use the instrumental if you can, since new vocals on top make matching harder.

```bash
python -m sample_breakdown analyze \
  projects/my-song/original_vocals.wav projects/my-song/beat_vocals.wav \
  --bpm 120 --bars 1-8,17-24 --pattern 0,4,10 -o projects/my-song/chops.json
```

`--pattern` is where the chop is triggered in each bar, counted in 16th notes from 0. Use `0` for one hit per bar.

**3. Fill in a config.** Copy `examples/config.json` into your project folder, then paste in `rate`, `chops`, `pattern` and `bars` from step 2. Check them against your DAW project.

**4. Preview, then render.** The result is a 30 fps MP4, 1920x1080 by default.

```bash
python -m sample_breakdown preview projects/my-song/config.json preview.jpg
python -m sample_breakdown render projects/my-song/config.json projects/my-song/breakdown.mp4
```

**For TikTok, Reels or Shorts,** add `--format 9:16`. It uses the same config and makes a 1080x1920 video that stacks the waveforms in rows and stays clear of the app's buttons and captions. It fits up to 24 bars of your song.

```bash
python -m sample_breakdown render projects/my-song/config.json projects/my-song/breakdown-vertical.mp4 --format 9:16
```

**For a quick cut,** add `--short`. It plays the `isolated` phrase from the original in close-up, zooms out to every chop while the phrase plays again pitched, pauses, flashes the chops through your song, then cuts to the song on its own. By default it shows the first 8 bars of chops, then 8 more bars and an extra second. It works with both formats.

```bash
python -m sample_breakdown render projects/my-song/config.json projects/my-song/breakdown-short.mp4 --format 9:16 --short
```

## Config

| Key | What it does |
| --- | --- |
| `audio` | The three audio files, relative to the config |
| `format` | `16:9` (default) or `9:16`. The `--format` option overrides it |
| `bpm`, `first_downbeat` | Tempo of your song, and the time of bar 1 in seconds |
| `rate` | How much faster than the original the chops play |
| `original.windows` | Parts of the original to show, as `[start, end]` in seconds. Every chop must fall inside one |
| `song.sections` | Bars of your song to show, in order |
| `song.outro_bars` | How long the song plays on after the breakdown |
| `song.title_at_bar` | When the title appears, in bars after the breakdown ends |
| `short` | Optional bars for `--short`, such as `{"start_bar": 1, "bars": 8, "outro_bars": 8, "extra_seconds": 1, "intro": [31.0, 35.0], "pause": 1}`. Set `intro` to `null` to open on the flip |
| `isolated`, `isolated_pitch` | The phrase used to demo the isolated and pitched vocal, and its shift in semitones |
| `pattern` | Chop hits in each bar, in 16ths |
| `chops` | Where each chop starts in the original, in seconds |
| `bars` | One entry per bar shown: `[chop number, semitones]`, or `null` for no chop |
| `brand` | Header, your name and the accent colour |
| `gain` | Volume of the original and vocal sections |

## Limits

- Each bar uses one chop, and every bar shares the same hit pattern.
- Detection assumes 4/4, a steady tempo and one playback speed for the whole flip.
- It is built around vocal samples. Instrumental samples may work if you skip `separate`, but this hasn't been tested.

## Credits

- Vocal isolation: the MDX-Net Voc_FT model by [Ultimate Vocal Remover](https://github.com/Anjok07/ultimatevocalremovergui) (Anjok07, aufr33 and contributors), downloaded from [TRvlvr/model_repo](https://github.com/TRvlvr/model_repo)
- Font: [Hanken Grotesk](https://github.com/marcologous/hanken-grotesk), under the SIL Open Font License (`sample_breakdown/fonts/OFL.txt`)

This tool doesn't clear samples. You need the rights to any music you publish with it.
