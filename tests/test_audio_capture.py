import wave
import numpy as np
from transcritor.audio_capture import float32_to_int16, write_wav, Recorder


def test_float32_to_int16_roundtrip():
    src = np.array([0.0, 1.0, -1.0, 0.5], dtype=np.float32)
    out = np.frombuffer(float32_to_int16(src.tobytes()), dtype=np.int16)
    assert out[0] == 0
    assert out[1] == 32767
    assert out[2] == -32767 or out[2] == -32768
    assert abs(int(out[3]) - 16383) <= 1


def test_write_wav_creates_valid_pcm16(tmp_path):
    frames = [np.zeros(100, dtype=np.int16).tobytes()]
    path = tmp_path / "a.wav"
    write_wav(str(path), frames, rate=16000, channels=1)
    with wave.open(str(path), "rb") as wf:
        assert wf.getframerate() == 16000
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getnframes() == 100


class FakeStream:
    def __init__(self, n_reads, chunk=256):
        self.rate = 16000
        self.channels = 1
        self._left = n_reads
        self._chunk = chunk
        self.closed = False

    def read_available(self):
        # frames disponíveis enquanto houver "leituras"; 0 simula silêncio
        return self._chunk if self._left > 0 else 0

    def read(self, n_frames):
        self._left -= 1
        return np.full(n_frames, 0.25, dtype=np.float32).tobytes()

    def close(self):
        self.closed = True


def test_recorder_records_and_stops(tmp_path):
    stream = FakeStream(n_reads=5)
    rec = Recorder(stream_factory=lambda: stream)
    path = tmp_path / "rec.wav"
    rec.start(str(path))
    assert rec.is_recording
    # deixa a thread consumir os reads disponiveis
    import time
    time.sleep(0.2)
    out = rec.stop()
    assert out == str(path)
    assert not rec.is_recording
    assert stream.closed
    with wave.open(str(path), "rb") as wf:
        assert wf.getnframes() > 0


def test_stop_before_start_raises():
    rec = Recorder(stream_factory=lambda: None)
    import pytest
    with pytest.raises(RuntimeError):
        rec.stop()
