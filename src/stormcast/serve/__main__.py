"""Run the local forecast API with Uvicorn."""

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Serve satellite forecasts from a local training run.")
    parser.add_argument("--config", required=True, type=Path, help="training config YAML")
    parser.add_argument("--run-dir", required=True, type=Path, help="run directory containing best.pt")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8100)
    args = parser.parse_args(argv)

    import uvicorn

    from stormcast.serve.app import create_app

    uvicorn.run(create_app(args.config, args.run_dir), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
