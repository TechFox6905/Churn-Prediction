#!/usr/bin/env python
"""
Run the FastAPI churn prediction service with Uvicorn.

Usage:
    python scripts/run_api.py
"""

import sys
from pathlib import Path

import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> None:
    """Start Uvicorn server for the FastAPI app."""
    uvicorn.run(
        "src.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
    )


if __name__ == "__main__":
    main()

