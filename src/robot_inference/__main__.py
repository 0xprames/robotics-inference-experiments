from __future__ import annotations

import argparse

from robot_inference.server import serve


def main() -> None:
    parser = argparse.ArgumentParser(description="Site-local System 2 stub")
    parser.add_argument("--bind", default="127.0.0.1:8080")
    args = parser.parse_args()
    host, _, port = args.bind.rpartition(":")
    serve(host or "127.0.0.1", int(port))


if __name__ == "__main__":
    main()
