# sample-breakdown

Turn a sample flip into an animated breakdown video. It plays the original, the isolated vocal, the pitched vocal and then your song, lighting up each slice of the original as your chops hit.

It can also work out the chops for you: which part of the original each bar uses, how far it was pitched and how fast it plays.

![Demo: the original with its chops lit up, pitched up 3 semitones, then each chop lighting up as the flip plays it](docs/demo.gif)

*The demo uses synthetic audio (a generated vocal from `bench/known_chops.py` and a simple drum loop), so no real music is in the repo. It was made with `init` and `render --short` exactly as described below.*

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

**1. Set up the project.** Give it the song you sampled and your finished song.

```bash
python -m sample_breakdown init original.wav song.wav --beat beat.wav --bpm 120 \
  -o projects/my-song \
  --title "My Song" --artist "My Name" --line "Produced by My Name" \
  --sample-title "Original Song" --sample-artist "Original Artist" --sample-line "(1980)"
```

This isolates the vocals, then works out the rhythm and speed of the chops, which part of the original each bar uses, how far it was pitched, which bars to show and where the sample pauses for breath. Everything goes into `projects/my-song/config.json`. Expect it to take around 10 minutes, most of it isolating vocals. The first run also downloads a model of about 67 MB.

- `--beat` is the instrumental. Use it if your song has vocals on top or a different arrangement from the beat. It must be the same tempo.
- `--flip-vocals` takes your chop stem on its own, exported from your DAW from the same start point as the beat. It gives the best results and skips a slow step. `--original-vocals` does the same for the original.
- `--downbeat` is the time of bar 1 in seconds, if the song doesn't start right on it.
- `--pattern` sets the hits in each bar in 16th notes, such as `0,4,10`, if it guesses wrong.

**2. Check the config** against your DAW project. The chops and pitches come from audio analysis, so give them a quick look.

**3. Preview, then render.** The result is a 30 fps MP4, 1920x1080 by default.

```bash
python -m sample_breakdown preview projects/my-song/config.json preview.jpg
python -m sample_breakdown render projects/my-song/config.json projects/my-song/breakdown.mp4
```

**For TikTok, Reels or Shorts,** add `--format 9:16`. It uses the same config and makes a 1080x1920 video that stacks the waveforms in rows and stays clear of the app's buttons and captions. It fits up to 24 bars of your song.

```bash
python -m sample_breakdown render projects/my-song/config.json projects/my-song/breakdown-vertical.mp4 --format 9:16
```

**For a quick cut,** add `--short`. It works with both formats and runs like this:

1. A second of black, then the original fades in on a close-up of a few chops.
2. The view zooms out to every chop while the sample keeps playing and glides up to pitch.
3. Another second of black, then the chops light up through your song.
4. The song title appears when the chops end and the song carries on by itself.

The close-up, zoom and ending are timed to the breaths in the vocal and the bars of your song.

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
| `short` | Optional settings for `--short`: `start_bar` and `bars` for the chops, `outro_bars` and `extra_seconds` for the song after them, `intro` for the `[start, end]` of the original to play (`null` skips it), `zoom_at` and `zoom_seconds` for the pitch glide, and `pause` for the length of each black screen |
| `isolated`, `isolated_pitch` | The phrase used to demo the isolated and pitched vocal, and its shift in semitones |
| `pattern` | Chop hits in each bar, in 16ths |
| `chops` | Where each chop starts in the original, in seconds |
| `bars` | One entry per bar shown: `[chop number, semitones]`, or `null` for no chop |
| `brand` | Header, your name and the accent colour |
| `gain` | Volume of the original and vocal sections. Leave it out to match them to your song |

## Limits

- Each bar uses one chop, and every bar shares the same hit pattern.
- Detection assumes 4/4, a steady tempo, one playback speed for the whole flip and pitches within 12 semitones.
- Chops that drift off the bar grid, or bars where the original's vocal is very quiet, may be missed. You can fix those by hand in `bars`.
- It is built around vocal samples. Instrumental samples haven't been tested.

You can also run the steps one at a time with `separate` and `analyze`. Add `-h` to any command to see its options.

## Credits

- Vocal isolation: the MDX-Net Voc_FT model by [Ultimate Vocal Remover](https://github.com/Anjok07/ultimatevocalremovergui) (Anjok07, aufr33 and contributors), downloaded from [TRvlvr/model_repo](https://github.com/TRvlvr/model_repo)
- Font: [Hanken Grotesk](https://github.com/marcologous/hanken-grotesk), under the SIL Open Font License (`sample_breakdown/fonts/OFL.txt`)

This tool doesn't clear samples. You need the rights to any music you publish with it.
