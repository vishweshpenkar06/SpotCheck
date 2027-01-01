"""SpotCheck CLI: `python -m spotcheck.cli identify path.jpg [--json]`."""

from __future__ import annotations

import argparse
import json
import sys


def cmd_identify(args: argparse.Namespace) -> int:
    from .pipeline import Identifier

    ident = Identifier(use_match_view=not args.no_match_view)
    results = ident.identify(args.image)
    payload = [r.model_dump() for r in results]
    if args.json:
        for p in payload:
            p.pop("match_view_png_base64", None)
        print(json.dumps(payload if len(payload) > 1 else payload[0], indent=2))
        return 0
    for i, r in enumerate(results):
        print(
            f"[{i + 1}/{len(results)}] status={r.status} model={r.model_version} threshold={r.unknown_threshold}"
        )
        if r.message:
            print(f"  note: {r.message}")
        for k, c in enumerate(r.candidates, 1):
            print(f"  #{k} {c.individual_id}  confidence={c.confidence:.3f}  score={c.score:.4f}")
        if r.timings_ms:
            print("  timings_ms:", {k: round(v, 1) for k, v in r.timings_ms.items()})
    print(f"\n{results[0].disclaimer}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="spotcheck", description="SpotCheck leopard re-identification CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("identify", help="Identify the leopard in an image")
    p.add_argument("image", help="path to an image file")
    p.add_argument("--json", action="store_true", help="print JSON")
    p.add_argument("--no-match-view", action="store_true", help="skip match view rendering (faster)")
    p.set_defaults(func=cmd_identify)
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
