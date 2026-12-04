"""Tests unitarios del pipeline de transcripción + diarización.

Todo corre offline: Whisper, PyAnnote y CUDA están mockeados en
``tests/conftest.py`` y ``tests/mocks.py``. No se descargan pesos y no
hace falta GPU.

Ejecutar con::

    pytest tests/test_pipeline.py -v
"""

from unittest.mock import MagicMock

import pytest

import map_diarization
from tests.mocks import FakeAnnotation


# ---------------------------------------------------------------------
# Whisper
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "cuda_available, expected_device",
    [(True, "cuda"), (False, "cpu")],
)
def test_load_whisper_model_uses_expected_device(
    pipeline, monkeypatch, cuda_available, expected_device
):
    monkeypatch.setattr(
        pipeline.torch.cuda, "is_available", lambda: cuda_available
    )
    fake_model = MagicMock(name="whisper_model")
    pipeline.whisper.load_model.return_value = fake_model

    model, device = pipeline.load_whisper_model("turbo")

    pipeline.whisper.load_model.assert_called_once_with(
        "turbo", device=expected_device
    )
    assert model is fake_model
    assert device == expected_device


def test_transcribe_audio_whisper_returns_raw_whisper_dict(pipeline):
    fake_model = MagicMock(name="whisper_model")
    asr_data = {
        "segments": [
            {"start": 0.0, "end": 1.0, "text": "Hola"},
            {"start": 1.2, "end": 2.0, "text": "¿Qué tal?"},
        ]
    }
    fake_model.transcribe.return_value = asr_data

    result = pipeline.transcribe_audio_whisper(
        fake_model, "audio.wav", language="es"
    )

    fake_model.transcribe.assert_called_once_with(
        "audio.wav", language="es", word_timestamps=True
    )
    assert result is asr_data


# ---------------------------------------------------------------------
# PyAnnote / diarización
# ---------------------------------------------------------------------

def _patch_from_pretrained(monkeypatch, pipeline_module, fake_pipeline_obj):
    """Evita que ``Pipeline.from_pretrained`` toque Hugging Face."""
    from_pretrained = MagicMock(
        name="Pipeline.from_pretrained", return_value=fake_pipeline_obj
    )
    monkeypatch.setattr(
        pipeline_module.Pipeline, "from_pretrained", from_pretrained
    )
    return from_pretrained


def test_diarize_audio_sends_hf_token_and_moves_pipeline_to_cuda(
    pipeline, monkeypatch
):
    monkeypatch.setenv("HF_AUTH_TOKEN", "hf_test_token")
    monkeypatch.setattr(pipeline.torch.cuda, "is_available", lambda: True)

    fake_pipeline_obj = MagicMock(name="pyannote_pipeline")
    annotation = MagicMock(name="diarization_annotation")
    fake_pipeline_obj.return_value = annotation
    from_pretrained = _patch_from_pretrained(
        monkeypatch, pipeline, fake_pipeline_obj
    )

    result = pipeline.diarize_audio("audio.wav", num_speakers=2)

    from_pretrained.assert_called_once_with(
        "pyannote/speaker-diarization-3.1",
        use_auth_token="hf_test_token",
    )
    # El mock de torch.device devuelve "device:<nombre>".
    fake_pipeline_obj.to.assert_called_once_with("device:cuda")
    fake_pipeline_obj.assert_called_once_with("audio.wav", num_speakers=2)
    assert result is annotation


def test_diarize_audio_stays_on_cpu_when_cuda_is_unavailable(
    pipeline, monkeypatch, capsys
):
    monkeypatch.setenv("HF_AUTH_TOKEN", "hf_test_token")
    monkeypatch.setattr(pipeline.torch.cuda, "is_available", lambda: False)

    fake_pipeline_obj = MagicMock(name="pyannote_pipeline")
    annotation = MagicMock(name="diarization_annotation")
    fake_pipeline_obj.return_value = annotation
    from_pretrained = _patch_from_pretrained(
        monkeypatch, pipeline, fake_pipeline_obj
    )

    result = pipeline.diarize_audio("audio.wav")

    from_pretrained.assert_called_once_with(
        "pyannote/speaker-diarization-3.1",
        use_auth_token="hf_test_token",
    )
    fake_pipeline_obj.to.assert_not_called()
    fake_pipeline_obj.assert_called_once_with("audio.wav")
    assert result is annotation
    assert "CUDA no está disponible" in capsys.readouterr().out


def test_diarize_audio_requires_hf_auth_token(pipeline, monkeypatch):
    monkeypatch.delenv("HF_AUTH_TOKEN", raising=False)

    fake_pipeline_obj = MagicMock(name="pyannote_pipeline")
    from_pretrained = _patch_from_pretrained(
        monkeypatch, pipeline, fake_pipeline_obj
    )

    with pytest.raises(EnvironmentError, match="HF_AUTH_TOKEN"):
        pipeline.diarize_audio("audio.wav")

    from_pretrained.assert_not_called()


# ---------------------------------------------------------------------
# Mapeo de diarización + Whisper
# ---------------------------------------------------------------------

def test_map_diarization_to_speakers_uses_label_not_confidence():
    annotation = FakeAnnotation(
        [
            (0.0, 1.5, "SPEAKER_00", 0.99),
            (1.5, 3.0, "SPEAKER_01", 0.35),
        ]
    )

    segments = map_diarization.map_diarization_to_speakers(annotation)

    assert annotation.itertracks_calls == [{"yield_label": True}]
    assert [segment["speaker"] for segment in segments] == [
        "SPEAKER_00",
        "SPEAKER_01",
    ]
    assert segments[0]["speaker"] != 0.99
    assert segments[1]["speaker"] != 0.35


def test_map_diarization_handles_whisper_segments_without_id():
    annotation = FakeAnnotation(
        [
            (0.0, 1.0, "SPEAKER_00", 0.91),
            (1.4, 3.0, "SPEAKER_01", 0.77),
        ]
    )
    asr_data = {
        "segments": [
            {"start": 0.0, "end": 0.9, "text": "Hola"},
            {"start": 1.5, "end": 2.5, "text": "¿Qué tal?"},
        ]
    }

    result = map_diarization.map_diarization(annotation, asr_data)

    assert [item["id"] for item in result] == [0, 1]
    assert [item["speakerId"] for item in result] == [
        "SPEAKER_00",
        "SPEAKER_01",
    ]
    assert [item["text"] for item in result] == ["Hola", "¿Qué tal?"]
    assert result[0]["timestamp"] == {"start": 0.0, "end": 0.9}


# ---------------------------------------------------------------------
# Pipeline completo, con ambos modelos mockeados
# ---------------------------------------------------------------------

def test_process_audio_end_to_end_with_mocked_models(pipeline, monkeypatch):
    monkeypatch.setenv("HF_AUTH_TOKEN", "hf_test_token")
    monkeypatch.setattr(pipeline.torch.cuda, "is_available", lambda: False)

    fake_whisper_model = MagicMock(name="whisper_model")
    fake_whisper_model.transcribe.return_value = {
        "segments": [
            {"start": 0.0, "end": 1.0, "text": "Hola"},
            {"start": 1.5, "end": 2.5, "text": "¿Qué tal?"},
        ]
    }
    pipeline.whisper.load_model.return_value = fake_whisper_model

    fake_pipeline_obj = MagicMock(name="pyannote_pipeline")
    fake_pipeline_obj.return_value = FakeAnnotation(
        [
            (0.0, 1.0, "SPEAKER_00", 0.88),
            (1.5, 2.5, "SPEAKER_01", 0.66),
        ]
    )
    _patch_from_pretrained(monkeypatch, pipeline, fake_pipeline_obj)

    result = pipeline.process_audio(
        "audio.wav", num_speakers=2, model_name="turbo", language="es"
    )

    assert [item["id"] for item in result] == [0, 1]
    assert [item["speakerId"] for item in result] == [
        "SPEAKER_00",
        "SPEAKER_01",
    ]
    assert [item["text"] for item in result] == ["Hola", "¿Qué tal?"]
