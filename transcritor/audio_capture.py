import threading
import time
import wave

import numpy as np

CHUNK = 1024


def float32_to_int16(buf: bytes) -> bytes:
    arr = np.frombuffer(buf, dtype=np.float32)
    clipped = np.clip(arr, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16).tobytes()


def write_wav(path: str, frames: list[bytes], rate: int, channels: int) -> None:
    with wave.open(path, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)  # PCM16
        wf.setframerate(rate)
        wf.writeframes(b"".join(frames))


class Recorder:
    def __init__(self, stream_factory):
        self._stream_factory = stream_factory
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._stream = None
        self._path: str | None = None

    @property
    def is_recording(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, wav_path: str) -> None:
        if self.is_recording:
            raise RuntimeError("Já está gravando")
        self._path = wav_path
        self._stop.clear()
        self._stream = self._stream_factory()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        # Captura NÃO bloqueante: o WASAPI loopback só entrega frames enquanto
        # há áudio tocando. Se lêssemos um número fixo de frames, o read()
        # ficaria bloqueado durante o silêncio e o stop() nunca seria atendido.
        # Em vez disso, drenamos apenas o que está disponível e dormimos um
        # pouco quando não há nada, checando o sinal de parada a cada iteração.
        frames: list[bytes] = []
        try:
            while not self._stop.is_set():
                avail = self._stream.read_available()
                if avail > 0:
                    frames.append(float32_to_int16(self._stream.read(avail)))
                else:
                    time.sleep(0.01)
        finally:
            write_wav(self._path, frames, self._stream.rate, self._stream.channels)
            self._stream.close()  # a thread dona fecha a stream

    def stop(self) -> str:
        if self._thread is None:
            raise RuntimeError("Não está gravando")
        self._stop.set()
        self._thread.join(timeout=10)
        path = self._path
        if not self._thread.is_alive():  # só limpa se a thread saiu de fato
            self._thread = None
            self._stream = None
        return path


class _LoopbackStream:
    """Adaptador real WASAPI loopback via pyaudiowpatch (float32)."""

    def __init__(self):
        import pyaudiowpatch as pyaudio
        self._pa = pyaudio.PyAudio()
        wasapi = self._pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        speakers = self._pa.get_device_info_by_index(wasapi["defaultOutputDevice"])
        if not speakers.get("isLoopbackDevice", False):
            for lb in self._pa.get_loopback_device_info_generator():
                if speakers["name"] in lb["name"]:
                    speakers = lb
                    break
            else:
                raise RuntimeError("Nenhum dispositivo de loopback WASAPI encontrado")
        self.rate = int(speakers["defaultSampleRate"])
        self.channels = int(speakers["maxInputChannels"])
        self._stream = self._pa.open(
            format=pyaudio.paFloat32,
            channels=self.channels,
            rate=self.rate,
            frames_per_buffer=CHUNK,
            input=True,
            input_device_index=speakers["index"],
        )

    def read_available(self) -> int:
        return self._stream.get_read_available()

    def read(self, n_frames: int) -> bytes:
        return self._stream.read(n_frames, exception_on_overflow=False)

    def close(self) -> None:
        self._stream.stop_stream()
        self._stream.close()
        self._pa.terminate()


def open_loopback_stream() -> _LoopbackStream:
    return _LoopbackStream()
