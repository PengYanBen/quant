"""JSON helpers: make API responses robust against NaN / Infinity floats.

pandas / numpy frequently produce ``NaN`` or ``±Infinity`` (missing values,
divide-by-zero). Starlette's ``JSONResponse`` serialises with
``json.dumps(..., allow_nan=False)``, which raises
``ValueError: Out of range float values are not JSON compliant`` on those values,
turning otherwise-fine endpoints into HTTP 500s.

``SafeJSONResponse`` recursively replaces any non-finite float with ``None`` before
serialising, so responses never fail on NaN/Inf. Set it as FastAPI's
``default_response_class`` to fix this class of bug globally.
"""
import json
import math
from typing import Any

from fastapi.responses import JSONResponse


def sanitize_json(obj: Any) -> Any:
    """Recursively convert non-finite floats (NaN / +Inf / -Inf) to None."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    return obj


class SafeJSONResponse(JSONResponse):
    """JSONResponse that never fails on NaN / Infinity values."""

    def render(self, content: Any) -> bytes:
        return json.dumps(
            sanitize_json(content),
            ensure_ascii=False,
            allow_nan=False,
            indent=None,
            separators=(",", ":"),
        ).encode("utf-8")
