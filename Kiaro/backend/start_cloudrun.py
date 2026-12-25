"""Cloud Run entrypoint for KAIRO (SNH-AI-02).

Binds immediately to 0.0.0.0:$PORT so Cloud Run startup probes succeed cleanly,
and optionally fetches Stage-0 ONNX model weights in the background when
``KAIRO_FETCH_MODELS=1`` is enabled.
"""
from __future__ import annotations

import logging
import os
import sys
import threading
from pathlib import Path

_BACKEND_ROOT = Path(__file__).resolve().parent
_VENDOR_DIR = _BACKEND_ROOT / "vendor"
if _VENDOR_DIR.is_dir() and str(_VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(_VENDOR_DIR))

try:
    import sqlite3  # noqa: F401
except ImportError:
    import pysqlite3

    sys.modules["sqlite3"] = pysqlite3

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("kairo.cloudrun")


def _maybe_fetch_models_async() -> None:
    if os.getenv("KAIRO_FETCH_MODELS", "0").strip().lower() not in ("1", "true", "yes"):
        return

    from app.config import get_settings
    from scripts.fetch_model_cache import DEFAULT_URL, download_and_extract, is_complete

    dest: Path = get_settings().model_cache_dir
    if is_complete(dest):
        logger.info("ONNX model cache already present in %s", dest)
        return

    def _worker() -> None:
        try:
            download_and_extract(DEFAULT_URL, dest)
            logger.info("Background ONNX model cache download finished: %s", dest)
        except Exception as exc:
            logger.warning("Background ONNX model cache download failed: %s", exc)

    threading.Thread(target=_worker, name="kairo-model-fetch", daemon=True).start()


def main() -> None:
    import uvicorn

    port = int(os.environ.get("PORT", "8080"))
    _maybe_fetch_models_async()
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=port,
        proxy_headers=True,
        forwarded_allow_ips="*",
        access_log=False,
    )


if __name__ == "__main__":
    main()
