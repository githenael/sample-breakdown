import argparse
import json
from pathlib import Path


def bar_list(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def main():
    p = argparse.ArgumentParser(prog="python -m sample_breakdown", description="Make sample breakdown videos.")
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("separate", help="isolate the vocals from a track")
    q.add_argument("input")
    q.add_argument("output")
    q = sub.add_parser("analyze", help="detect chops, order and pitch")
    q.add_argument("original_vocals")
    q.add_argument("flip_vocals")
    q.add_argument("--bpm", type=float, required=True)
    q.add_argument("--bars", type=bar_list, required=True, help="bars of the flip to analyze, e.g. 1-8,25-40")
    q.add_argument("--pattern", type=lambda s: [float(x) for x in s.split(",")], default=[0],
                   help="where the chop is triggered in each bar, in 16ths, e.g. 0,4,10")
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

    if a.cmd == "separate":
        from .separate import run
        run(a.input, a.output)
    elif a.cmd == "analyze":
        from .analyze import run
        r = run(a.original_vocals, a.flip_vocals, a.bpm, a.bars, a.pattern, a.downbeat, a.threshold, rate=a.rate)
        r = {"bpm": a.bpm, "first_downbeat": a.downbeat, "pattern": a.pattern, **r}
        print(json.dumps(r))
        if a.output:
            Path(a.output).write_text(json.dumps(r, indent=2))
    else:
        from .render import Breakdown
        b = Breakdown(json.loads(Path(a.config).read_text()), Path(a.config).parent, a.format, a.short)
        (b.preview if a.cmd == "preview" else b.render)(a.output)


if __name__ == "__main__":
    main()
