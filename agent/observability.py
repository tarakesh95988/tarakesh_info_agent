"""Fundamental 13: Observability with OpenLIT.

openlit.init() auto-instruments the `ollama` SDK (see agent/llm.py), so every chat /
stream / embed call becomes an OpenTelemetry span with latency, token counts and an
estimated cost (from data/pricing.json). Spans are exported over OTLP to the OpenLIT
dashboard (or any OTel collector).

Start the dashboard (Docker):
  git clone https://github.com/openlit/openlit && cd openlit && docker compose up -d
  -> UI at http://127.0.0.1:3000, OTLP receiver at http://127.0.0.1:4318

Enable with AGENT_OPENLIT_ENABLED=true in .env. Off by default so tests and offline
runs don't try to export telemetry.
"""
from __future__ import annotations

import logging
import os

from config import settings

log = logging.getLogger(__name__)
_initialized = False


def _pricing_path() -> str | None:
    """OpenLIT treats an absolute Windows path ('C:/...') as a URL (scheme 'c'), so pass a relative path."""
    pricing = settings.openlit_pricing_json
    if not pricing.is_file():
        return None
    try:
        return os.path.relpath(pricing)
    except ValueError:  # different drive than the cwd: no relative path exists
        log.warning("Pricing file %s must be on the same drive as the working directory", pricing)
        return None


def _reachable(endpoint: str, timeout: float = 1.0) -> bool:
    """Quick TCP check so a missing collector gives one warning instead of endless export retries."""
    import socket
    from urllib.parse import urlparse
    u = urlparse(endpoint)
    try:
        with socket.create_connection((u.hostname or "127.0.0.1", u.port or 4318), timeout=timeout):
            return True
    except OSError:
        return False


def setup_observability(service: str = "atlas-agent") -> bool:
    """Initialize OpenLIT once per process. Returns True if tracing is active."""
    global _initialized
    if _initialized:
        return True
    if not settings.openlit_enabled:
        return False
    try:
        import openlit
    except ImportError:
        log.warning("AGENT_OPENLIT_ENABLED is set but openlit is not installed: pip install openlit")
        return False
    if settings.otlp_endpoint and not _reachable(settings.otlp_endpoint):
        log.warning("OpenLIT tracing disabled: no collector at %s. Start it (docker compose up -d in the "
                    "openlit folder) and restart the app, or set AGENT_OPENLIT_ENABLED=false.", settings.otlp_endpoint)
        print(f"[observability] No OpenLIT collector at {settings.otlp_endpoint}; tracing disabled for this run.")
        return False

    openlit.init(
        application_name=service,
        environment=settings.openlit_environment,
        otlp_endpoint=settings.otlp_endpoint or None,   # None -> print spans to console
        pricing_json=_pricing_path(),
        capture_message_content=settings.openlit_capture_content,
        disable_batch=False,
    )
    _initialized = True
    return True


def span(name: str, **attributes):
    """Context manager for a custom parent span (groups the LLM calls made inside it).
    Returns a no-op span when OpenTelemetry isn't installed or tracing is off."""
    try:
        from opentelemetry import trace
    except ImportError:
        from contextlib import nullcontext
        return nullcontext()
    cm = trace.get_tracer("atlas").start_as_current_span(name)

    class _Span:
        def __enter__(self):
            self.s = cm.__enter__()
            for k, v in attributes.items():
                self.s.set_attribute(k, v)
            return self.s

        def __exit__(self, *exc):
            return cm.__exit__(*exc)
    return _Span()
