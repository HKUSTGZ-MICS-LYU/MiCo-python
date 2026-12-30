"""Local-only Cactus 4 reference tasks. No SDK import until a validated request.

Use a dedicated process per (family, weights, library). The pinned SDK caches its
native handle and loaded models globally; do not mix this adapter with direct SDK
calls or other users of the process environment. The CLI verifies hashes first.
"""

import json
import os
import struct
import threading
import wave
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter


TASKS = {
    "needle3": ("complete", "extract", "embed"),
    "whistle": ("transcribe", "embed"),
    "mirage": ("describe", "extract"),
}
_WEIGHTS = {
    "needle3": "CACTUS_NEEDLE_WEIGHTS",
    "whistle": "CACTUS_WHISTLE_WEIGHTS",
    "mirage": "CACTUS_MIRAGE_WEIGHTS",
}
_INPUT = {"needle3": "text", "whistle": "audio", "mirage": "image"}
_VISION = {"sections", "fields", "conf", "mask_format", "language", "keywords"}
_OPTIONS = {
    ("needle3", "complete"): {"max_new_tokens"},
    ("needle3", "extract"): {"max_new_tokens", "strict"},
    ("whistle", "transcribe"): {"language", "keywords", "word_timestamps"},
    ("mirage", "describe"): _VISION,
    ("mirage", "extract"): _VISION,
}
_lock = threading.Lock()
_binding = None


def _file(path, label):
    if not isinstance(path, (str, Path)) or not str(path).strip():
        raise ValueError(f"{label} must be a local file path")
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{label} file not found: {path}")
    if not path.stat().st_size:
        raise ValueError(f"empty {label} file: {path}")
    return str(path)


def _string(value):
    return isinstance(value, str) and bool(value.strip()) and "\0" not in value


def _tool(schema):
    if not (isinstance(schema, dict) and _string(schema.get("name"))
            and isinstance(schema.get("parameters", {}), dict)):
        raise ValueError("Needle tools and extraction schema must be named SDK tool objects")


def _validate(family, task, payload):
    if not isinstance(family, str) or task not in TASKS.get(family, ()):
        raise ValueError(f"unsupported Cactus task: {family}/{task}")
    if not isinstance(payload, dict):
        raise ValueError("payload must be a JSON object")
    key = _INPUT[family]
    allowed = {key, "options"}
    if task == "extract":
        allowed.add("schema")
        schema = payload.get("schema")
        if not isinstance(schema, dict) or not schema:
            raise ValueError("extract requires a nonempty schema object")
        if family == "needle3":
            _tool(schema)
    if family == "needle3" and task != "embed":
        allowed.add("system")
        system = payload.get("system", "")
        if not isinstance(system, str) or "\0" in system:
            raise ValueError("system must be a string without NULs")
    if task == "complete":
        allowed.add("tools")
        tools = payload.get("tools", [])
        if not isinstance(tools, list):
            raise ValueError("tools must be an array of SDK tool objects")
        for tool in tools:
            _tool(tool)
    unknown = payload.keys() - allowed
    if unknown:
        raise ValueError(f"unsupported {family}/{task} payload keys: {unknown}")
    value = payload.get(key)
    if not _string(value):
        raise ValueError(f"{key} must be a nonempty string without NULs")
    if key != "text":
        value = _file(value, key)

    options = payload.get("options", {})
    _validate_options(family, task, options)
    try:
        json.dumps(payload, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("payload must contain only JSON data") from exc
    return value, options


def _validate_options(family, task, options):
    if not isinstance(options, dict):
        raise ValueError("options must be a JSON object")
    unknown = options.keys() - _OPTIONS.get((family, task), set())
    if unknown:
        raise ValueError(f"unsupported {family}/{task} options: {unknown}")
    limit = options.get("max_new_tokens", 512)
    if type(limit) is not int or not 0 < limit < 2**31:
        raise ValueError("max_new_tokens must be a positive 32-bit integer")
    for flag in ("strict", "word_timestamps"):
        if flag in options and not isinstance(options[flag], bool):
            raise ValueError(f"{flag} must be a boolean")
    if options.get("language") is not None and not _string(options["language"]):
        raise ValueError("language must be a string")
    keywords = options.get("keywords")
    if keywords is not None and not _string(keywords):
        if not isinstance(keywords, list) or not all(map(_string, keywords)):
            raise ValueError("keywords must be a string or a list of strings")


def _update_environment(changes):
    for key, value in changes.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


@contextmanager
def _offline(family, weights, library):
    changes = dict.fromkeys(_WEIGHTS.values())
    changes.update(CACTUS_LIB_PATH=library, HF_HUB_OFFLINE="1", CACTUS_TELEMETRY="0")
    changes[_WEIGHTS[family]] = weights
    previous = {key: os.environ.get(key) for key in changes}
    try:
        _update_environment(changes)
        yield
    finally:
        _update_environment(previous)


def _sdk(family, weights, library):
    global _binding
    try:
        import cactus
        from cactus.agent import runtime
    except ImportError as exc:
        raise RuntimeError("official backend requires optional cactus-compute==4.4.0 "
                           f"and its dependencies: {exc}") from exc
    if getattr(cactus, "__version__", None) != "4.4.0":
        raise RuntimeError("official backend requires cactus-compute==4.4.0")
    with runtime.lock:
        binding = (family, weights, library)
        if runtime._lib_handles:
            if (*binding, runtime._lib_handles.get(3)) != _binding:
                raise RuntimeError("Cactus runtime already loaded; start a fresh process for these artifacts")
        else:
            # Mirror 4.4.0's runtime._lib, but bind only this file. Its default
            # _load_cdll can fetch an alternate libc build after a failed dlopen,
            # even with CACTUS_LIB_PATH. All three models use engine key 3.
            handle = runtime.bind(runtime.load_library(library))
            handle.cactus_set_threads(runtime._threads)
            runtime._lib_handles[3] = handle
            _binding = (*binding, handle)
    return cactus


def _invoke(sdk, family, task, weights, payload, value, options):
    if family == "whistle":
        model = sdk.Whistle(weights=weights)
        try:
            if task == "embed":
                return model.embed(value)
            return model.transcribe(value, **options)
        except (wave.Error, struct.error, ZeroDivisionError) as exc:
            raise ValueError(f"invalid WAV file {value}: {exc}") from exc
    if family == "mirage":
        model = sdk.Mirage(weights=weights)
        if task == "extract":
            return model.extract(value, payload["schema"], **options)
        return model.describe(value, **options)
    # Needle uses the base override. Passing weights= to Cactus would instead
    # spawn the SDK's fine-tune worker. The public extractor is stateless.
    if task == "extract":
        return sdk.extract(value, payload["schema"], system=payload.get("system"), **options)
    with sdk.Cactus(tools=payload.get("tools"), system=payload.get("system"),
                    auto_date=False, stateless=True) as model:
        if task == "embed":
            return model.embed(value)
        return model.complete(value, **options)


def run_official(family: str, task: str, *, weights: Path, library: Path, payload: dict) -> dict:
    """Run one independent request; preserve the SDK's raw result, including None.

    ``elapsed_ms`` includes SDK import and model setup, not input validation.
    Needle ``complete`` never executes proposed calls. SDK 4.4.0's separate
    ``extract`` API uses its own date handling; pass a dated system for replay.
    """
    value, options = _validate(family, task, payload)
    weights = _file(weights, "weights")
    library = _file(library, "library")
    with _lock, _offline(family, weights, library):
        start = perf_counter()
        sdk = _sdk(family, weights, library)
        try:
            result = _invoke(sdk, family, task, weights, payload, value, options)
        except ImportError as exc:
            raise RuntimeError(f"missing optional Cactus dependency: {exc}") from exc
        elapsed_ms = (perf_counter() - start) * 1000
    try:
        json.dumps(result, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Cactus returned a non-JSON result") from exc
    return {"result": result, "elapsed_ms": elapsed_ms}
