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


def _warmup(model) -> None:
    """Roda uma inferência mínima (silêncio) para forçar o carregamento das
    libs de GPU (cuBLAS/cuDNN). Se faltarem, a exceção estoura aqui — no
    load_model — permitindo o fallback para CPU antes do primeiro uso real,
    em vez de quebrar durante a transcrição."""
    import numpy as np

    silence = np.zeros(16000, dtype=np.float32)
    list(model.transcribe(silence)[0])


def load_model(model_size: str, device: str | None = None,
               compute_type: str | None = None):
    from faster_whisper import WhisperModel
    if device is None or compute_type is None:
        auto_device, auto_compute = select_device()
        device = device or auto_device
        compute_type = compute_type or auto_compute
    try:
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
        if device == "cuda":
            _warmup(model)  # valida que a inferência na GPU funciona de fato
        return model
    except Exception:
        # fallback robusto para CPU se a GPU não puder ser usada
        # (falha na construção OU na inferência, ex.: cuBLAS/cuDNN ausente)
        return WhisperModel(model_size, device="cpu", compute_type="int8")


def transcribe(wav_path: str, model, language: str = "pt") -> dict:
    segments, info = model.transcribe(wav_path, language=language)
    segments = list(segments)
    return {
        "text": segments_to_text(segments),
        "language": getattr(info, "language", language),
        "duration": float(getattr(info, "duration", 0.0)),
    }
