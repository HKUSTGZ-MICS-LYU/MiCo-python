"""Exercise the optional Cactus 4.4.0 API without importing the real SDK."""

import json
import os
import sys
import tempfile
import threading
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from mico_cactus import official


TOOL = {"name": "set_level", "parameters": {
    "type": "object", "properties": {"level": {"type": "integer"}}, "required": ["level"],
}}


class TestOfficial(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.weights = self.root / "model.cact"
        self.lib = self.root / "libcactus.so"
        self.audio = self.root / "input.wav"
        self.image = self.root / "input.png"
        for path in (self.weights, self.lib, self.audio, self.image):
            path.write_bytes(b"mock")

        self.runtime = SimpleNamespace(_lib_handles={}, _threads=0, lock=threading.RLock(),
                                       bind=Mock(), load_library=Mock())
        self.sdk = SimpleNamespace(__version__="4.4.0", Cactus=MagicMock(), extract=Mock(),
                                   Whistle=Mock(), Mirage=Mock())
        self.needle = self.sdk.Cactus.return_value.__enter__.return_value
        self.whistle = self.sdk.Whistle.return_value
        self.mirage = self.sdk.Mirage.return_value
        modules = {"cactus": self.sdk, "cactus.agent": SimpleNamespace(runtime=self.runtime)}
        for patcher in (patch.dict(sys.modules, modules), patch.object(official, "_binding", None),
                        patch.dict(os.environ, CACTUS_LIB_PATH="wrong", CACTUS_NEEDLE_WEIGHTS="wrong",
                                   CACTUS_MIRAGE_WEIGHTS="wrong", HF_HUB_OFFLINE="0", CACTUS_TELEMETRY="1")):
            patcher.start()
            self.addCleanup(patcher.stop)
        os.environ.pop("CACTUS_WHISTLE_WEIGHTS", None)
        self.original_env = self.overrides()

    @staticmethod
    def overrides():
        return {key: value for key, value in os.environ.items()
                if key.startswith("CACTUS_") or key == "HF_HUB_OFFLINE"}

    def request(self, family, task, **payload):
        try:
            response = official.run_official(family, task, weights=self.weights,
                                             library=self.lib, payload=payload)
        finally:
            self.assertEqual(self.overrides(), self.original_env)
        self.assertEqual(set(response), {"elapsed_ms", "result"})
        self.assertGreaterEqual(response["elapsed_ms"], 0)
        json.dumps(response, allow_nan=False)
        return response["result"]

    def check_overrides(self, active):
        self.assertEqual(os.environ["CACTUS_TELEMETRY"], "0")
        self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
        self.assertEqual(os.environ["CACTUS_LIB_PATH"], str(self.lib))
        for name in ("NEEDLE", "WHISTLE", "MIRAGE"):
            expected = str(self.weights) if name == active else None
            self.assertEqual(os.environ.get(f"CACTUS_{name}_WEIGHTS"), expected)

    def test_complete_is_stateless_and_returns_proposals_without_execution(self):
        raw = {"type": "call", "function_calls": [{"name": "set_level", "arguments": {"level": 5}}],
               "confidence": None, "suppressed_calls": [], "validation": {"ungrounded": []}}
        self.needle.complete.return_value = raw
        original_import = __import__

        def check_import(name, *args, **kwargs):
            if name == "cactus":
                self.check_overrides("NEEDLE")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=check_import):
            result = self.request("needle3", "complete", text="level 5", tools=[TOOL],
                                  system="Only explicit levels.", options={"max_new_tokens": 24})
        self.assertEqual(result, raw)
        self.runtime.load_library.assert_called_once_with(str(self.lib))
        self.runtime.bind.assert_called_once_with(self.runtime.load_library.return_value)
        self.assertIs(self.runtime._lib_handles[3], self.runtime.bind.return_value)
        self.runtime.bind.return_value.cactus_set_threads.assert_called_once_with(0)
        self.sdk.Cactus.assert_called_once_with(tools=[TOOL], system="Only explicit levels.",
                                               auto_date=False, stateless=True)
        self.needle.complete.assert_called_once_with("level 5", max_new_tokens=24)
        self.needle.run.assert_not_called()
        self.sdk.Cactus.return_value.__exit__.assert_called_once()

    def test_text_extraction_preserves_no_call_and_strict_option(self):
        self.sdk.extract.return_value = None
        self.assertIsNone(self.request("needle3", "extract", text="not explicit", schema=TOOL,
                                       system="date: 2025-01-01", options={"strict": False}))
        self.sdk.extract.assert_called_once_with("not explicit", TOOL, system="date: 2025-01-01", strict=False)
        self.sdk.Cactus.assert_not_called()

    def test_text_embedding_keeps_the_flat_vector(self):
        self.needle.embed.return_value = [0.5, -0.25]
        self.assertEqual(self.request("needle3", "embed", text="test"), [0.5, -0.25])
        self.needle.embed.assert_called_once_with("test")

    def test_whistle_passes_wav_and_options_and_preserves_timestamps(self):
        options = {"language": "en", "keywords": ["MiCo"], "word_timestamps": True}
        raw = {"text": "MiCo", "language": "en", "words": [{"start": 0, "end": 0.5}], "ttft_ms": 1.5}

        def transcribe(audio, language=None, keywords=None, word_timestamps=False):
            self.check_overrides("WHISTLE")
            return raw

        self.whistle.transcribe.side_effect = transcribe
        self.assertEqual(self.request("whistle", "transcribe", audio=str(self.audio), options=options), raw)
        self.sdk.Whistle.assert_called_once_with(weights=str(self.weights))
        self.whistle.transcribe.assert_called_once_with(str(self.audio), **options)
        self.whistle.embed.return_value = [0.5, 0.75]
        self.assertEqual(self.request("whistle", "embed", audio=str(self.audio)), [0.5, 0.75])
        self.whistle.embed.assert_called_once_with(str(self.audio))

    def test_mirage_describe_and_extract_use_the_ordered_form(self):
        options = {"sections": ["objects"], "mask_format": "bitmap", "conf": 0.5}

        def describe(image, *, options=None, language=None, keywords=None, **settings):
            self.check_overrides("MIRAGE")
            return {"objects": []}

        self.mirage.describe.side_effect = describe
        self.assertEqual(self.request("mirage", "describe", image=str(self.image), options=options),
                         {"objects": []})
        self.sdk.Mirage.assert_called_once_with(weights=str(self.weights))
        self.mirage.describe.assert_called_once_with(str(self.image), **options)
        form = {"pet": {"enum": ["dog", "cat"]}, "legs": {"type": "integer", "minimum": 0, "maximum": 4}}
        self.mirage.extract.return_value = {"form": {"pet": "cat", "legs": 4}}
        result = self.request("mirage", "extract", image=str(self.image), schema=form, options={"language": "pl"})
        self.assertEqual(result["form"]["pet"], "cat")
        self.mirage.extract.assert_called_once_with(str(self.image), form, language="pl")
        self.assertEqual(list(self.mirage.extract.call_args.args[1]), ["pet", "legs"])

    def test_invalid_requests_never_load_the_runtime(self):
        invalid = [
            ("unknown", "embed", {}), ("needle3", "run", {}), ("whistle", "complete", {}),
            ("needle3", "complete", {"text": " "}), ("needle3", "embed", {"text": "bad\0text"}),
            ("needle3", "complete", {"text": "hi", "tools": [lambda: None]}),
            ("needle3", "complete", {"text": "hi", "options": {"audio": str(self.audio)}}),
            ("needle3", "complete", {"text": "hi", "options": {"max_new_tokens": True}}),
            ("needle3", "extract", {"text": "hi", "schema": {"name": ""}}),
            ("needle3", "embed", {"text": "hi", "system": "unsupported"}),
            ("whistle", "transcribe", {"audio": str(self.audio), "options": {"word_timestamps": 1}}),
            ("whistle", "embed", {"audio": str(self.audio), "options": {"language": "en"}}),
            ("mirage", "extract", {"image": str(self.image), "schema": {}}),
            ("mirage", "describe", {"image": str(self.image), "options": {"conf": float("nan")}}),
            ("mirage", "describe", {"image": str(self.image), "options": {"weights": "other"}}),
        ]
        for family, task, payload in invalid:
            with self.subTest(family=family, task=task, payload=payload), self.assertRaises(ValueError):
                self.request(family, task, **payload)
        self.runtime.load_library.assert_not_called()

    def test_missing_inputs_and_artifacts(self):
        for family, task, payload in [("mirage", "describe", {"image": str(self.root)}),
                                      ("whistle", "embed", {"audio": str(self.root / "absent.wav")})]:
            with self.assertRaises(FileNotFoundError):
                self.request(family, task, **payload)
        self.lib.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "library"):
            self.request("needle3", "embed", text="test")
        self.weights = self.root / "missing.cact"
        with self.assertRaisesRegex(FileNotFoundError, "weights"):
            self.request("needle3", "embed", text="test")
        self.runtime.load_library.assert_not_called()

    def test_missing_or_incompatible_sdk(self):
        with patch.dict(sys.modules, {"cactus": None}), self.assertRaisesRegex(RuntimeError, "cactus-compute"):
            self.request("needle3", "embed", text="test")
        self.sdk.__version__ = "3.0.0"
        with self.assertRaisesRegex(RuntimeError, "4.4.0"):
            self.request("needle3", "embed", text="test")
        self.runtime.load_library.assert_not_called()

    def test_bad_library_fails_before_sdk_fallback(self):
        self.runtime.load_library.side_effect = OSError("invalid ELF")
        with self.assertRaisesRegex(OSError, "invalid ELF"):
            self.request("needle3", "embed", text="test")
        self.sdk.Cactus.assert_not_called()

    def test_failed_inference_closes_agent_and_restores_environment(self):
        self.needle.complete.side_effect = RuntimeError("engine error")
        with self.assertRaisesRegex(RuntimeError, "engine error"):
            self.request("needle3", "complete", text="test")
        self.sdk.Cactus.return_value.__exit__.assert_called_once()

    def test_invalid_wav(self):
        self.whistle.transcribe.side_effect = wave.Error("missing data chunk")
        with self.assertRaisesRegex(ValueError, "invalid WAV"):
            self.request("whistle", "transcribe", audio=str(self.audio))

    def test_missing_lazy_dependency(self):
        self.mirage.describe.side_effect = ImportError("Pillow")
        with self.assertRaisesRegex(RuntimeError, "Pillow"):
            self.request("mirage", "describe", image=str(self.image))

    def test_nonfinite_embedding_is_not_reported_as_json(self):
        self.needle.embed.return_value = [float("inf")]
        with self.assertRaisesRegex(RuntimeError, "non-JSON"):
            self.request("needle3", "embed", text="test")

    def test_refuses_unknown_runtime_and_switching_loaded_artifacts(self):
        self.runtime._lib_handles[3] = object()
        with self.assertRaisesRegex(RuntimeError, "fresh process"):
            self.request("needle3", "embed", text="test")
        self.runtime._lib_handles.clear()
        self.needle.embed.return_value = [1.0]
        self.request("needle3", "embed", text="test")
        self.request("needle3", "embed", text="again")
        self.runtime.load_library.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, "fresh process"):
            self.request("whistle", "embed", audio=str(self.audio))
        self.lib = self.root / "other.so"
        self.lib.write_bytes(b"other")
        with self.assertRaisesRegex(RuntimeError, "fresh process"):
            self.request("needle3", "embed", text="no")
        self.sdk.Whistle.assert_not_called()


if __name__ == "__main__":
    unittest.main()
