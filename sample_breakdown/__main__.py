import argparse
import json
from pathlib import Path


def bar_list(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def numbers(s):
    return [float(x) for x in s.split(",")]


def main():
    p = argparse.ArgumentParser(prog="python -m sample_breakdown", description="Make sample breakdown videos.")
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("init", help="set up a whole project from the audio")
    q.add_argument("original", help="the song you sampled")
    q.add_argument("song", help="your finished song or beat")
    q.add_argument("-o", "--output", required=True, help="project folder, e.g. projects/my-song")
    q.add_argument("--bpm", type=float, required=True)
    q.add_argument("--beat", help="the instrumental, if the song has new vocals or a new arrangement")
    q.add_argument("--downbeat", type=float, default=0, help="time of bar 1 in the song, in seconds")
    q.add_argument("--beat-downbeat", type=float, default=0, help="time of bar 1 in the beat")
    q.add_argument("--original-vocals", help="isolated vocal of the original, to skip separation")
    q.add_argument("--flip-vocals", help="your chop stem, or isolated vocals of the beat, to skip separation")
    q.add_argument("--bars", type=bar_list, help="bars to analyze (default: all)")
    q.add_argument("--pattern", type=numbers, help="chop hits per bar in 16ths, e.g. 0,4,10 (default: detect)")
    q.add_argument("--rate", type=float, help="playback speed of the chops (default: detect)")
    for name in ("title", "artist", "line", "sample-title", "sample-artist", "sample-line", "accent"):
        q.add_argument("--" + name)
    q = sub.add_parser("separate", help="isolate the vocals from a track")
    q.add_argument("input")
    q.add_argument("output")
    q = sub.add_parser("analyze", help="detect chops, order and pitch")
    q.add_argument("original_vocals")
    q.add_argument("flip_vocals")
    q.add_argument("--bpm", type=float, required=True)
    q.add_argument("--bars", type=bar_list, required=True, help="bars of the flip to analyze, e.g. 1-8,25-40")
    q.add_argument("--pattern", type=numbers,
                   help="where the chop is triggered in each bar, in 16ths, e.g. 0,4,10 (default: detect)")
    q.add_argument("--downbeat", type=float, default=0, help="time of bar 1 in seconds")
    q.add_argument("--rate", type=float, help="playback speed, if you already know it")
    q.add_argument("--threshold", type=float, default=.6, help="lowest score to accept")
    q.add_argument("-o", "--output", help="write the result as JSON")
    for name, text in (("preview", "draw four frames to check the layout"), ("render", "make the video")):
        q = sub.add_parser(name, help=text)
        q.add_argument("config")
        q.add_argument("--format", choices=["16:9", "9:16"], help="overrides the config (default 16:9)")
        q.add_argument("output")
        q.add_argument("--short", action="store_true", help="skip the original and open on the flip")
    a = p.parse_args()

    if a.cmd == "init":
        from .auto import build
        info = {k: getattr(a, k) for k in ("title", "artist", "line", "sample_title", "sample_artist",
                                           "sample_line", "accent")}
        build(a.original, a.song, a.output, a.bpm, a.beat, a.original_vocals, a.flip_vocals, a.downbeat,
              a.beat_downbeat, a.pattern, a.bars, a.rate, info)
    elif a.cmd == "separate":
        from .separate import run
        run(a.input, a.output)
    elif a.cmd == "analyze":
        from .analyze import run
        r = run(a.original_vocals, a.flip_vocals, a.bpm, a.bars, a.pattern, a.downbeat, a.threshold, rate=a.rate)
        r = {"bpm": a.bpm, "first_downbeat": a.downbeat, **r}
        print(json.dumps(r))
        if a.output:
            Path(a.output).write_text(json.dumps(r, indent=2))
    else:
        from .render import Breakdown
        b = Breakdown(json.loads(Path(a.config).read_text()), Path(a.config).parent, a.format, a.short)
        (b.preview if a.cmd == "preview" else b.render)(a.output)


if __name__ == "__main__":
    main()
