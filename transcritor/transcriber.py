def _cuda_available() -> bool:
    try:
        from ctranslate2 import get_cuda_device_count
        return get_cuda_device_count() > 0
    except Exception:
        return False


def select_device(cuda_available=_cuda_available) -> tuple[str, str]:
    if cuda_available():
        return ("cuda", "float16")
    return ("cpu", "int8")


def segments_to_text(segments) -> str:
    return " ".join(seg.text.strip() for seg in segments).strip()


def load_model(model_size: str, device: str | None = None,
               compute_type: str | None = None):
    from faster_whisper import WhisperModel
    if device is None or compute_type is None:
        auto_device, auto_compute = select_device()
        device = device or auto_device
        compute_type = compute_type or auto_compute
    try:
        return WhisperModel(model_size, device=device, compute_type=compute_type)
    except Exception:
        # fallback robusto para CPU se o carregamento na GPU falhar
        return WhisperModel(model_size, device="cpu", compute_type="int8")


def transcribe(wav_path: str, model, language: str = "pt") -> dict:
    segments, info = model.transcribe(wav_path, language=language)
    segments = list(segments)
    return {
        "text": segments_to_text(segments),
        "language": getattr(info, "language", language),
        "duration": float(getattr(info, "duration", 0.0)),
    }
