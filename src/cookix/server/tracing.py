"""Optional OpenTelemetry tracing for the HTTP server.

Kept behind an optional import and a no-op default, for two reasons. The core
library should not acquire a tracing stack to answer a query, and a server whose
collector is unreachable must keep serving rather than fail requests — so every
failure path here degrades to "no spans" rather than raising.

Enable with ``COOKIX_OTEL_ENDPOINT=http://collector:4318/v1/traces`` and
``pip install "cookix[otel]"``. Without both, :func:`get_tracer` returns a tracer
whose spans do nothing, so call sites need no conditionals.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from typing import Any

log = logging.getLogger("cookix.tracing")


class _NoopSpan:
    """Accepts everything a real span does and records nothing."""

    def set_attribute(self, key: str, value: Any) -> None:
        return None

    def record_exception(self, exc: BaseException) -> None:
        return None

    def set_status(self, *args: Any, **kwargs: Any) -> None:
        return None


class NoopTracer:
    """Default tracer: valid to call, produces nothing."""

    enabled = False

    @contextmanager
    def span(self, name: str, **attributes: Any):
        yield _NoopSpan()


class OtelTracer:
    """Wraps an OpenTelemetry tracer in the same tiny interface."""

    enabled = True

    def __init__(self, tracer: Any) -> None:
        self._tracer = tracer

    @contextmanager
    def span(self, name: str, **attributes: Any):
        with self._tracer.start_as_current_span(name) as sp:
            for key, value in attributes.items():
                try:
                    sp.set_attribute(key, value)
                except Exception:  # noqa: BLE001 - telemetry must not break serving
                    pass
            try:
                yield sp
            except BaseException as exc:
                try:
                    sp.record_exception(exc)
                except Exception:  # noqa: BLE001
                    pass
                raise


def get_tracer(endpoint: str | None = None,
               service_name: str = "cookix") -> NoopTracer | OtelTracer:
    """Build a tracer, or a no-op one if tracing is off or unavailable.

    Never raises. A missing dependency, a bad endpoint or a broken exporter all
    produce the no-op tracer and a log line — losing telemetry is an acceptable
    outcome, refusing to serve is not.
    """
    endpoint = endpoint or os.environ.get("COOKIX_OTEL_ENDPOINT") or None
    if not endpoint:
        return NoopTracer()
    try:  # pragma: no cover - needs the optional dependency
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        provider = TracerProvider(
            resource=Resource.create({"service.name": service_name})
        )
        provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint))
        )
        trace.set_tracer_provider(provider)
        return OtelTracer(trace.get_tracer(service_name))
    except ImportError:
        log.warning(
            'COOKIX_OTEL_ENDPOINT is set but OpenTelemetry is not installed; '
            'tracing disabled. Install with: pip install "cookix[otel]"'
        )
        return NoopTracer()
    except Exception as exc:  # noqa: BLE001 - see the docstring
        log.warning("tracing disabled: %s", exc)
        return NoopTracer()
