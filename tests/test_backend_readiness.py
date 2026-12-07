"""Backend readiness checks exercise a separate Python process with fake packages."""

import os
import subprocess
import sys

import pytest

from prompt2music import envs
from prompt2music.errors import BackendNotReadyError


def _point_backend_at(cfg, monkeypatch, tmp_path, modules, *, backend="musicgen"):
    fake = tmp_path / "packages"
    fake.mkdir()
    for name, contents in modules.items():
        (fake / f"{name}.py").write_text(contents, encoding="utf-8")
    monkeypatch.setenv(f"PROMPT2MUSIC_PYTHON_{backend.upper()}", sys.executable)
    monkeypatch.setattr(envs, "worker_env", lambda cfg: {**os.environ, "PYTHONPATH": str(fake)})
    return fake


@pytest.mark.parametrize("broken", ["torch", "transformers"])
def test_present_but_unimportable_backend_is_not_ready(cfg, monkeypatch, tmp_path, broken):
    modules = dict.fromkeys(("torch", "transformers", "numpy"), "")
    modules[broken] = 'raise OSError("fixture: cannot load native library")\n'
    _point_backend_at(cfg, monkeypatch, tmp_path, modules)

    result = envs.probe(cfg, "musicgen", refresh=True)
    assert not result.ok
    assert result.missing == []
    assert broken in result.error and "cannot load native library" in result.error
    with pytest.raises(BackendNotReadyError, match="cannot load native library"):
        envs.require_backend(cfg, "musicgen")


def test_tone_probe_does_not_import_optional_torch(cfg, monkeypatch, tmp_path):
    marker = tmp_path / "torch-loaded"
    _point_backend_at(cfg, monkeypatch, tmp_path, {
        "torch": f"from pathlib import Path\nPath({str(marker)!r}).touch()\n",
    }, backend="tone")

    assert envs.probe(cfg, "tone", refresh=True).ok
    assert not marker.exists()


def test_nonzero_probe_exit_is_not_ready(cfg, monkeypatch):
    monkeypatch.setattr(envs.subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess(
        args[0], 9, '{"missing":[],"torch":{}}\n', "",
    ))
    result = envs.probe(cfg, "tone", refresh=True)
    assert not result.ok and "9" in result.error


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux worker setup")
def test_explicit_cuda_driver_precedes_nixos_fallback(cfg, monkeypatch, tmp_path):
    from prompt2music._shared import nixos

    fallback = tmp_path / "default-driver"
    fallback.mkdir()
    override = str(tmp_path / "matching-driver")
    monkeypatch.setattr(nixos, "DRIVER_LIB_DIRS", (str(fallback),))
    monkeypatch.setenv("AI_MEDIA_EXTRA_LD_PATH", "/wheel-libs")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/previous-libs")
    monkeypatch.setenv(nixos.CUDA_DRIVER_OVERRIDE, override)
    monkeypatch.delenv("TRITON_LIBCUDA_PATH", raising=False)

    env = envs.worker_env(cfg)
    assert env["LD_LIBRARY_PATH"].split(":") == [
        override, str(fallback), "/wheel-libs", "/previous-libs",
    ]
    assert env["TRITON_LIBCUDA_PATH"] == override
    assert os.environ["LD_LIBRARY_PATH"] == "/previous-libs"
    monkeypatch.setenv("TRITON_LIBCUDA_PATH", "/explicit-triton")
    assert envs.worker_env(cfg)["TRITON_LIBCUDA_PATH"] == "/explicit-triton"
    monkeypatch.delenv(nixos.CUDA_DRIVER_OVERRIDE)
    assert envs.worker_env(cfg)["LD_LIBRARY_PATH"].split(":")[0] == str(fallback)
