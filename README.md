# sample-breakdown

Turn a sample flip into an animated breakdown video. It plays the original, the isolated vocal, the pitched vocal and then your song, lighting up each slice of the original as your chops hit.

It can also work out the chops for you: which part of the original each bar uses, how far it was pitched and how fast it plays.

![The breakdown of jaded: Love Is in the Air by Rose Royce with its chops lit up, pitched up 8 semitones, then each chop lighting up as the flip plays it](docs/jaded.gif)

*The breakdown of my song "jaded", which samples "Love Is in the Air" by Rose Royce. The GIF is silent; the real video plays the audio along with it.*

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

![Demo: the original with its chops lit up, pitched up 3 semitones, then each chop lighting up as the flip plays it](docs/demo.gif)

*This demo uses synthetic audio (a generated vocal from `bench/known_chops.py` and a simple drum loop), so you can make it yourself. It was made with `init` and `render --short` exactly as described above.*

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

## How the chop finder works, and how it was made faster

For every bar of the flip, `analyze.py` compares the bar's pitch features (a constant-Q spectrogram) with every moment of the original, at each pitch shift (−12 to +12 semitones) and playback speed. For one shift, `m[f, t]` is the cosine similarity between bar frame `f` and original frame `t`. A chop that starts at original time `t` scores the weighted sum of `m` along the frames of each hit, offset by how far into the hit each frame is (times the speed). The best `t` across shifts and speeds is the chop.

**Known-answer benchmark** (`bench/known_chops.py`): a synthetic original vocal and a flip built from it with 3 chops at known times, pitched +3/−2/+5 semitones and sped up 1.15×. Because we built the flip, we can score every bar and time the run.

**What profiling showed:** 53% of the time was the matrix product `m = q.T @ z`, and 21% was normalizing the original. Neither depends on the hit pattern or the speed, but both were recomputed for every pattern (9) and every speed in the fine search (13).

**Fix:** normalize the original once per pitch shift for the whole run, and build `m` once per (bar, shift), then score every pattern and speed against it (`bar_scores`). The scoring math is unchanged. `tests/test_analyze.py` checks the new code against the original loop on random inputs.

| 3-minute original, 8 bars | before | after |
|---|---|---|
| hit pattern given | 13.5 s | 8.9 s (1.5×) |
| hit pattern found automatically | 67.9 s | 31.0 s (2.2×) |
| bars matched correctly | 88% | 88% (same answers) |

```bash
python -m bench.known_chops --seconds 180 --auto   # accuracy + time
python -m pytest tests                              # new code == original loop
```
