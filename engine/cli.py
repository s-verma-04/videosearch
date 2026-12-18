"""Command line:
  python -m engine.cli add VIDEO [VIDEO ...] [--subtitles FILE.srt]
  python -m engine.cli search "a dog on the beach" [--video ID]
  python -m engine.cli list
  python -m engine.cli show ID
  python -m engine.cli remove ID"""
import argparse
import sys

from . import library
from .search import fmt_time, search, search_lab


def progress(fraction, message=""):
    print(f"\r  {fraction:5.0%}  {message:50s}", end="", file=sys.stderr, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m engine.cli", description="AI video search")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add", help="analyse videos and add them to the library")
    a.add_argument("videos", nargs="+")
    a.add_argument("--subtitles", help=".srt or .vtt file (only with a single video)")
    a.add_argument("--lab", action="store_true", help="also index with the lab model (synthetic shapes)")
    s = sub.add_parser("search", help="find moments")
    s.add_argument("query")
    s.add_argument("--video")
    s.add_argument("--lab", action="store_true", help="use the lab model (coloured shapes)")
    s.add_argument("-n", type=int, default=10)
    sub.add_parser("list", help="list the library")
    sh = sub.add_parser("show", help="scenes and detections of one video")
    sh.add_argument("id")
    r = sub.add_parser("remove", help="remove a video from the library")
    r.add_argument("id")
    args = ap.parse_args(argv)

    if args.cmd == "add":
        from .indexer import index_video
        for v in args.videos:
            print(v, file=sys.stderr)
            vid = index_video(v, subtitles=args.subtitles if len(args.videos) == 1 else None, progress=progress, lab=args.lab)
            m = library.load(vid)
            print(f"\n  -> {vid}: {len(m['shots'])} shots, {len(m['scenes'])} scenes, "
                  f"{len(m['segments'])} moments in {m['index_seconds']}s")
    elif args.cmd == "search":
        if args.lab:
            results, unknown = search_lab(args.query, args.video, args.n)
            if unknown:
                print("unknown to the lab model:", ", ".join(unknown), file=sys.stderr)
        else:
            results, _ = search(args.query, video=args.video, top_k=args.n)
        if not results:
            print("No confident match.")
        for r in results:
            print(f"{r.score:.2f}  {r.video:24s} {fmt_time(r.start):>6s}-{fmt_time(r.end):<6s} {r.caption}"
                  + (f"   [{'; '.join(r.reasons)}]" if r.reasons else ""))
    elif args.cmd == "list":
        for m in library.all_videos():
            print(f"{m['id']:28s} {fmt_time(m['duration']):>7s}  {len(m['shots']):4d} shots  {m['name']}")
    elif args.cmd == "show":
        m = library.load(args.id)
        for s in m["segments"]:
            print(f"{fmt_time(s['start']):>6s}-{fmt_time(s['end']):<6s} shot {s['shot'] + 1:3d} "
                  f"scene {s['scene'] + 1:3d}  {s['caption']}")
    elif args.cmd == "remove":
        library.delete(args.id)
        print("removed", args.id)


if __name__ == "__main__":
    main()
