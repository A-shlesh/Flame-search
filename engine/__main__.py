"""Run the engine: python -m engine --port 8787"""

import argparse
import logging

import uvicorn

from .server import create_app


def main() -> None:
    parser = argparse.ArgumentParser(prog="engine")
    parser.add_argument("--port", type=int, default=8787)
    port = parser.parse_args().port
    logging.basicConfig(level=logging.WARNING)  # httpx logs full URLs at INFO
    uvicorn.run(create_app(), host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
