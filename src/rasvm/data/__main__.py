"""Command line: python -m rasvm.data {fetch,verify,install} [names...] --root DIR"""

from __future__ import annotations

import argparse
import sys

from .store import DataIntegrityError, fetch, install_from_dir, names, verify


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rasvm.data")
    ap.add_argument("command", choices=["fetch", "verify", "install"])
    ap.add_argument("datasets", nargs="*", help="default: all")
    ap.add_argument("--root", default="data")
    ap.add_argument("--from", dest="src", help="local folder for 'install'")
    ap.add_argument("--archives", help="folder of already downloaded archives for 'fetch'")
    args = ap.parse_args(argv)

    status = 0
    for name in names(args.datasets):
        try:
            if args.command == "fetch":
                fetch(args.root, name, archives=args.archives)
            elif args.command == "install":
                if not args.src:
                    ap.error("install needs --from DIR")
                install_from_dir(args.src, args.root, name)
            problems = verify(args.root, name)
        except DataIntegrityError as e:
            problems = [str(e)]
        if problems:
            status = 1
            print(f"{name}: FAILED")
            for p in problems:
                print(f"  {p}")
        else:
            print(f"{name}: ok")
    return status


if __name__ == "__main__":
    sys.exit(main())
