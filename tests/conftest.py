"""Configuración de pytest para correr el pipeline 100% offline.

Importante: los stubs de ``whisper``/``torch``/``pyannote`` se instalan
ANTES de importar ``pipeline``. De esa forma los tests no necesitan los
paquetes pesados, no descargan pesos y no requieren GPU.
"""

from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = PROJECT_ROOT / "app"

for path in (str(PROJECT_ROOT), str(APP_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from tests.mocks import install_offline_model_stubs  # noqa: E402

install_offline_model_stubs()

import pipeline as pipeline_module  # noqa: E402


@pytest.fixture(autouse=True)
def reset_model_stubs(monkeypatch):
    """Cada test arranca sin token, en CPU y con los mocks limpios."""
    whisper_stub = sys.modules["whisper"]
    whisper_stub.load_model.reset_mock()
    whisper_stub.load_model.side_effect = None
    whisper_stub.load_model.return_value = None

    monkeypatch.setattr(pipeline_module.torch.cuda, "is_available", lambda: False)
    monkeypatch.delenv("HF_AUTH_TOKEN", raising=False)

    yield


@pytest.fixture
def pipeline():
    """Módulo ``app/pipeline.py`` ya importado con los stubs offline."""
    return pipeline_module
