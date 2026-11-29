"""Command line: build the bank, ask a language model, analyze, draw."""
from __future__ import annotations

import argparse
import json


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="taste-rate", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bank", help="train every configuration on every task (resumable)")
    b.add_argument("--tasks", default="", help="comma-separated; default all")
    j = sub.add_parser("judge", help="ask a language model about the sampled pairs (resumable)")
    j.add_argument("--model", required=True, help="qwen05, qwen15 or smol17")
    j.add_argument("--threads", type=int, default=4)
    sub.add_parser("analyze", help="write results/ from the bank and any judge files")
    sub.add_parser("figures", help="draw docs/img/ from results/")
    args = p.parse_args(argv)
    if args.cmd == "bank":
        from .bank import build

        build([t for t in args.tasks.split(",") if t] or None)
    elif args.cmd == "judge":
        from . import lm
        from .bank import load

        print(lm.run(args.model, load().mean(axis=2), args.threads))
    elif args.cmd == "analyze":
        from .experiments import write

        s = write()
        for k, x in s["predictions"].items():
            print(f"{k:4} {x['verdict']:14} {json.dumps(x['observed'], default=float)[:230]}")
        print(s["count"])
    elif args.cmd == "figures":
        from .figures import draw_all

        draw_all()


if __name__ == "__main__":
    main()
