"""One-command launcher for the Argus Eyes Investigation Dashboard."""

from __future__ import annotations

import argparse
import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Argus Eyes Network AML Investigation Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    args = parser.parse_args()

    uvicorn.run("argus_eyes.api:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
