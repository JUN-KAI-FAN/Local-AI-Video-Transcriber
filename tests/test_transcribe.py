"""
Automated tests for transcribe.py

Fast unit tests (default): mock Whisper/model — no GPU or model download.
Integration tests: set RUN_WHISPER_INTEGRATION=1 — requires venv + tiny model download.
"""

import importlib
import os
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

# Project root on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _import_transcribe_module():
    """Import transcribe with a clean module cache when needed."""
    if "transcribe" in sys.modules:
        return sys.modules["transcribe"]
    return importlib.import_module("transcribe")


class TestResolveCpuThreads(unittest.TestCase):
    def test_override_from_env(self):
        transcribe = _import_transcribe_module()
        with mock.patch.dict(os.environ, {"WHISPER_CPU_THREADS": "3"}, clear=False):
            self.assertEqual(transcribe._resolve_cpu_threads(), 3)

    def test_invalid_override_falls_back(self):
        transcribe = _import_transcribe_module()
        with mock.patch.dict(os.environ, {"WHISPER_CPU_THREADS": "bad"}, clear=False):
            with mock.patch.object(transcribe.os, "cpu_count", return_value=8):
                self.assertEqual(transcribe._resolve_cpu_threads(), 4)

    def test_caps_at_four_threads(self):
        transcribe = _import_transcribe_module()
        env = os.environ.copy()
        env.pop("WHISPER_CPU_THREADS", None)
        with mock.patch.dict(os.environ, env, clear=True):
            with mock.patch.object(transcribe.os, "cpu_count", return_value=16):
                self.assertEqual(transcribe._resolve_cpu_threads(), 4)


class TestFormatTimestamp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.transcribe = _import_transcribe_module()

    def test_zero(self):
        self.assertEqual(self.transcribe.format_timestamp(0), "00:00:00,000")

    def test_with_milliseconds(self):
        self.assertEqual(self.transcribe.format_timestamp(65.5), "00:01:05,500")

    def test_over_one_hour(self):
        self.assertEqual(self.transcribe.format_timestamp(3661.123), "01:01:01,123")


class TestGetVideoFiles(unittest.TestCase):
    def setUp(self):
        self.transcribe = _import_transcribe_module()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.orig_cwd = os.getcwd()
        os.chdir(self.tmp.name)
        self.addCleanup(os.chdir, self.orig_cwd)

    def _touch(self, name):
        Path(name).touch()

    def test_finds_supported_extensions(self):
        self._touch("a.mp4")
        self._touch("b.MKV")
        self._touch("notes.txt")
        self._touch("clip.webm")
        self.assertEqual(
            self.transcribe.get_video_files(),
            ["a.mp4", "b.MKV", "clip.webm"],
        )

    def test_empty_when_no_videos(self):
        self._touch("readme.txt")
        self.assertEqual(self.transcribe.get_video_files(), [])


class TestModelCache(unittest.TestCase):
    def setUp(self):
        self.transcribe = _import_transcribe_module()
        self.transcribe.clear_model_cache()

    def tearDown(self):
        self.transcribe.clear_model_cache()

    def test_get_model_path_uses_cache(self):
        with mock.patch.object(self.transcribe, "require_dependencies"), mock.patch.object(
            self.transcribe,
            "_download_model_snapshot",
            return_value="/fake/model/path",
        ) as mock_download:
            path1 = self.transcribe.get_model_path("tiny")
            path2 = self.transcribe.get_model_path("tiny")
            self.assertEqual(path1, "/fake/model/path")
            self.assertEqual(path2, "/fake/model/path")
            mock_download.assert_called_once()

    def test_download_falls_back_to_second_endpoint(self):
        with mock.patch.object(self.transcribe, "snapshot_download") as mock_snap:
            mock_snap.side_effect = [Exception("mirror down"), "/cached/path"]
            with mock.patch.object(
                self.transcribe,
                "_hf_download_endpoints",
                return_value=["https://hf-mirror.com", "https://huggingface.co"],
            ):
                path = self.transcribe._download_model_snapshot("Systran/faster-whisper-tiny")
            self.assertEqual(path, "/cached/path")
            self.assertEqual(mock_snap.call_count, 2)
            self.assertEqual(
                mock_snap.call_args_list[1].kwargs["endpoint"],
                "https://huggingface.co",
            )

    def test_load_whisper_model_reuses_instance(self):
        fake_model = object()
        with mock.patch.object(
            self.transcribe, "get_model_path", return_value="/fake/model"
        ), mock.patch.object(
            self.transcribe, "WhisperModel", return_value=fake_model, create=True
        ) as mock_ctor:
            m1 = self.transcribe.load_whisper_model("tiny")
            m2 = self.transcribe.load_whisper_model("tiny")
            self.assertIs(m1, fake_model)
            self.assertIs(m2, fake_model)
            mock_ctor.assert_called_once()

    def test_load_whisper_model_falls_back_to_cpu(self):
        with mock.patch.object(
            self.transcribe, "get_model_path", return_value="/fake/model"
        ), mock.patch.object(self.transcribe, "WhisperModel", create=True) as mock_ctor:
            mock_ctor.side_effect = [
                Exception("no cuda int8"),
                Exception("no cuda fp16"),
                mock.sentinel.cpu_model,
            ]
            model = self.transcribe.load_whisper_model("tiny")
            self.assertIs(model, mock.sentinel.cpu_model)
            self.assertEqual(mock_ctor.call_count, 3)
            self.assertEqual(mock_ctor.call_args_list[0].kwargs["device"], "cuda")
            self.assertEqual(mock_ctor.call_args_list[1].kwargs["compute_type"], "float16")
            self.assertEqual(mock_ctor.call_args_list[2].kwargs["device"], "cpu")


class TestWriteOutputs(unittest.TestCase):
    def setUp(self):
        self.transcribe = _import_transcribe_module()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_buffered_write_matches_expected_format(self):
        video = Path(self.tmp.name) / "clip.mp4"
        segments = [
            SimpleNamespace(start=0.0, end=1.0, text="A"),
            SimpleNamespace(start=1.0, end=2.5, text="B"),
        ]
        txt, srt, count = self.transcribe.write_transcription_outputs(
            str(video), iter(segments)
        )
        self.assertEqual(count, 2)
        self.assertEqual(Path(txt).read_text(encoding="utf-8"), "A\nB\n")
        self.assertIn("1\n00:00:00,000 --> 00:00:01,000\nA\n\n", Path(srt).read_text(encoding="utf-8"))


class TestTranscribeVideo(unittest.TestCase):
    def setUp(self):
        self.transcribe = _import_transcribe_module()
        self.transcribe.clear_model_cache()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def tearDown(self):
        self.transcribe.clear_model_cache()

    def _fake_segments(self):
        return [
            SimpleNamespace(start=0.0, end=1.5, text="第一句"),
            SimpleNamespace(start=1.5, end=3.0, text="第二句"),
        ]

    def test_writes_txt_and_srt(self):
        video = Path(self.tmp.name) / "sample.mp4"
        video.touch()

        fake_info = SimpleNamespace(
            language="zh", language_probability=0.99, duration=3.0
        )
        mock_model = mock.MagicMock()
        mock_model.transcribe.return_value = (iter(self._fake_segments()), fake_info)

        fake_audio = object()
        with mock.patch.object(self.transcribe, "require_dependencies"), mock.patch.object(
            self.transcribe, "prepare_audio_input", return_value=fake_audio
        ), mock.patch.object(
            self.transcribe, "load_whisper_model", return_value=mock_model
        ):
            self.transcribe.transcribe_video(str(video), model_size="tiny")

        mock_model.transcribe.assert_called_once()
        self.assertIs(mock_model.transcribe.call_args.args[0], fake_audio)

        txt_path = video.with_suffix(".txt")
        srt_path = video.with_suffix(".srt")
        self.assertTrue(txt_path.exists())
        self.assertTrue(srt_path.exists())

        txt = txt_path.read_text(encoding="utf-8")
        self.assertIn("第一句\n", txt)
        self.assertIn("第二句\n", txt)

        srt = srt_path.read_text(encoding="utf-8")
        self.assertRegex(srt, r"1\n00:00:00,000 --> 00:00:01,500\n第一句\n")
        self.assertRegex(srt, r"2\n00:00:01,500 --> 00:00:03,000\n第二句\n")

        call_kw = mock_model.transcribe.call_args.kwargs
        self.assertEqual(call_kw["language"], "zh")
        self.assertEqual(call_kw["beam_size"], self.transcribe.BEAM_SIZE)
        self.assertTrue(call_kw["vad_filter"])
        self.assertFalse(call_kw["condition_on_previous_text"])
        self.assertEqual(call_kw["log_progress"], self.transcribe.SHOW_PROGRESS)

    def test_gpu_tries_int8_float16_before_float16(self):
        with mock.patch.object(
            self.transcribe, "get_model_path", return_value="/fake"
        ), mock.patch.object(
            self.transcribe, "WhisperModel", create=True
        ) as mock_ctor:
            mock_ctor.return_value = mock.sentinel.gpu_model
            self.transcribe.load_whisper_model("tiny")
            first = mock_ctor.call_args_list[0]
            self.assertEqual(first.kwargs["compute_type"], "int8_float16")
            self.assertEqual(mock_ctor.call_count, 1)


class TestProcessPriority(unittest.TestCase):
    def test_windows_priority_no_crash(self):
        transcribe = _import_transcribe_module()
        with mock.patch.object(transcribe.sys, "platform", "win32"):
            with mock.patch.object(transcribe.ctypes, "windll") as windll:
                windll.kernel32.GetCurrentProcess.return_value = 1
                windll.kernel32.SetPriorityClass.return_value = 1
                transcribe.set_low_process_priority()
                windll.kernel32.SetPriorityClass.assert_called_once()

    def test_skipped_on_non_windows(self):
        transcribe = _import_transcribe_module()
        with mock.patch.object(transcribe.sys, "platform", "linux"):
            transcribe.set_low_process_priority()


class TestRequireDependencies(unittest.TestCase):
    def test_raises_when_deps_missing(self):
        transcribe = _import_transcribe_module()
        original = transcribe._DEPS_AVAILABLE
        try:
            transcribe._DEPS_AVAILABLE = False
            with self.assertRaises(ImportError):
                transcribe.require_dependencies()
        finally:
            transcribe._DEPS_AVAILABLE = original


def _make_silent_wav(path: Path, duration_sec: float = 0.5, sample_rate: int = 16000):
    n_frames = int(sample_rate * duration_sec)
    with wave.open(str(path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_frames)


def _integration_enabled():
    transcribe = _import_transcribe_module()
    return (
        os.environ.get("RUN_WHISPER_INTEGRATION") == "1"
        and transcribe._DEPS_AVAILABLE
    )


@unittest.skipUnless(
    _integration_enabled(),
    "Set RUN_WHISPER_INTEGRATION=1 and install venv deps for integration tests",
)
class TestWhisperIntegration(unittest.TestCase):
    """End-to-end with real tiny model (slow, needs network on first run)."""

    @classmethod
    def setUpClass(cls):
        cls.transcribe = _import_transcribe_module()
        cls.transcribe.require_dependencies()

    def setUp(self):
        self.transcribe.clear_model_cache()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def tearDown(self):
        self.transcribe.clear_model_cache()

    def test_transcribe_silent_wav_produces_outputs(self):
        wav = Path(self.tmp.name) / "silent.wav"
        _make_silent_wav(wav, duration_sec=1.0)

        self.transcribe.transcribe_video(str(wav), model_size="tiny")

        txt = wav.with_suffix(".txt")
        srt = wav.with_suffix(".srt")
        self.assertTrue(txt.exists())
        self.assertTrue(srt.exists())
        # Silent audio may yield zero segments; files should still be created


class TestBatchScriptsExist(unittest.TestCase):
    """Sanity checks for project entry points."""

    def test_required_files_exist(self):
        root = PROJECT_ROOT
        for name in (
            "transcribe.py",
            "run_transcribe.bat",
            "setup_env.bat",
            "run_tests.bat",
            "requirements.txt",
            "requirements-gpu.txt",
            ".gitignore",
            "README.md",
        ):
            self.assertTrue((root / name).exists(), f"missing {name}")

    def test_run_tests_invokes_unittest(self):
        content = (PROJECT_ROOT / "run_tests.bat").read_text(encoding="utf-8")
        self.assertIn("unittest", content.lower())

    def test_requirements_pins_faster_whisper(self):
        content = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8")
        self.assertIn("faster-whisper>=1.0", content)

    def test_gitignore_excludes_venv_and_outputs(self):
        content = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
        self.assertIn("venv/", content)
        self.assertIn("*.whisper16k.wav", content)
        self.assertIn("*.srt", content)

    def test_readme_states_windows_only(self):
        content = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("Windows 10", content)
        self.assertIn("setup_env.bat", content)
        self.assertIn("python transcribe.py", content)


if __name__ == "__main__":
    unittest.main(verbosity=2)
