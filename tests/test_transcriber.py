from transcritor.transcriber import select_device, segments_to_text, transcribe


def test_select_device_cuda():
    assert select_device(cuda_available=lambda: True) == ("cuda", "float16")


def test_select_device_cpu():
    assert select_device(cuda_available=lambda: False) == ("cpu", "int8")


class FakeSegment:
    def __init__(self, text):
        self.text = text


def test_segments_to_text():
    segs = [FakeSegment("  Olá "), FakeSegment("mundo.")]
    assert segments_to_text(segs) == "Olá mundo."


class FakeInfo:
    language = "pt"
    duration = 12.5


class FakeModel:
    def transcribe(self, path, language=None, **kw):
        assert language == "pt"
        return ([FakeSegment("Texto "), FakeSegment("transcrito.")], FakeInfo())


def test_transcribe_returns_dict():
    out = transcribe("qualquer.wav", model=FakeModel(), language="pt")
    assert out["text"] == "Texto transcrito."
    assert out["language"] == "pt"
    assert out["duration"] == 12.5
