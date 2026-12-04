"""Fakes reutilizables para correr los tests sin internet y sin GPU.

El pipeline real importa ``whisper``, ``torch`` y ``pyannote.audio``.
Esos imports se reemplazan por los stubs livianos de este módulo *antes*
de importar ``pipeline`` (ver ``tests/conftest.py``), así que los tests
nunca tocan Hugging Face, no descargan pesos y no necesitan CUDA.
"""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock


class FakeSegment:
    """Reemplazo mínimo de ``pyannote.core.Segment``."""

    def __init__(self, start: float, end: float) -> None:
        self.start = start
        self.end = end


class FakeAnnotation:
    """Reemplazo mínimo de ``pyannote.core.Annotation``.

    ``tracks`` es una lista de tuplas ``(start, end, label, confidence)``.
    Con ``yield_label=True`` (el único modo que usa el pipeline) el
    iterador devuelve ``(segment, label, confidence)``, tal como espera
    el contrato de ``app/map_diarization.py``.
    """

    def __init__(self, tracks):
        self._tracks = list(tracks)
        self.itertracks_calls = []

    def itertracks(self, yield_label=False):
        self.itertracks_calls.append({"yield_label": yield_label})
        for start, end, label, confidence in self._tracks:
            if yield_label:
                yield FakeSegment(start, end), label, confidence
            else:
                yield FakeSegment(start, end), label


class _StubPipeline:
    """Placeholder de ``pyannote.audio.Pipeline``.

    Los tests reemplazan ``from_pretrained`` por un ``MagicMock`` para
    que no haya ninguna petición de red. Si un test se olvida de
    mockearlo, falla con un mensaje claro en vez de intentar descargar
    el modelo.
    """

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        raise AssertionError(
            "pyannote Pipeline.from_pretrained fue llamado sin mock. "
            "Parchealo en el test (ver tests/test_pipeline.py)."
        )


def _is_stub(module_name: str) -> bool:
    module = sys.modules.get(module_name)
    return bool(getattr(module, "__offline_test_stub__", False))


def install_offline_model_stubs() -> None:
    """Instala módulos falsos de ``whisper``/``torch``/``pyannote``/``dotenv``.

    Debe ejecutarse antes de ``import pipeline``. Es idempotente.
    """

    if _is_stub("whisper") and _is_stub("torch") and _is_stub("pyannote.audio"):
        return

    # --- torch -------------------------------------------------------
    torch_stub = types.ModuleType("torch")
    torch_stub.__offline_test_stub__ = True
    torch_stub.cuda = types.SimpleNamespace(is_available=lambda: False)

    def _device(name: str) -> str:
        # Valor determinista para poder afirmar qué objeto se le pasa a
        # ``pipeline.to(...)``.
        return f"device:{name}"

    torch_stub.device = _device
    sys.modules["torch"] = torch_stub

    # --- whisper -----------------------------------------------------
    whisper_stub = types.ModuleType("whisper")
    whisper_stub.__offline_test_stub__ = True
    whisper_stub.load_model = MagicMock(name="whisper.load_model")
    sys.modules["whisper"] = whisper_stub

    # --- dotenv ------------------------------------------------------
    dotenv_stub = types.ModuleType("dotenv")
    dotenv_stub.__offline_test_stub__ = True
    dotenv_stub.load_dotenv = lambda *args, **kwargs: None
    sys.modules["dotenv"] = dotenv_stub

    # --- pyannote.audio ---------------------------------------------
    pyannote_stub = types.ModuleType("pyannote")
    pyannote_stub.__offline_test_stub__ = True
    pyannote_audio_stub = types.ModuleType("pyannote.audio")
    pyannote_audio_stub.__offline_test_stub__ = True
    pyannote_audio_stub.Pipeline = _StubPipeline
    pyannote_stub.audio = pyannote_audio_stub
    sys.modules["pyannote"] = pyannote_stub
    sys.modules["pyannote.audio"] = pyannote_audio_stub
