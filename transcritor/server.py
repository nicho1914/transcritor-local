import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from . import storage
from .config import Config


class SyncExecutor:
    def submit(self, fn: Callable[[], None]) -> None:
        fn()


class ThreadExecutor:
    def submit(self, fn: Callable[[], None]) -> None:
        threading.Thread(target=fn, daemon=True).start()


@dataclass
class Deps:
    config: Config
    recorder: object
    transcribe_fn: Callable[[str], dict]
    summarize_fn: Callable[[str], dict]
    executor: object


class JobManager:
    def __init__(self, deps: Deps):
        self.deps = deps
        self.state = "idle"
        self.last_id: str | None = None
        self.error: str | None = None
        self._wav_path: str | None = None

    def start(self) -> None:
        if self.state in ("recording", "processing"):
            raise HTTPException(status_code=409, detail="Gravação ou processamento em andamento")
        sid = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self._wav_path = str(Path(self.deps.config.recordings_dir) / f"{sid}.wav")
        self.last_id = sid
        self.error = None
        self.deps.recorder.start(self._wav_path)
        self.state = "recording"

    def stop(self) -> str:
        if self.state != "recording":
            raise HTTPException(status_code=409, detail="Não está gravando")
        self.deps.recorder.stop()
        self.state = "processing"
        job_id = self.last_id
        self.deps.executor.submit(lambda: self._process(self._wav_path, job_id))
        return job_id

    def _process(self, wav_path: str, job_id: str) -> None:
        try:
            tr = self.deps.transcribe_fn(wav_path)
            try:
                summ = self.deps.summarize_fn(tr["text"])
            except Exception as exc:  # Ollama fora do ar etc.
                summ = {"title": "Transcrição", "summary":
                        f"(Resumo indisponível: {exc})", "key_points": [],
                        "action_items": []}
            session = storage.Session(
                id=job_id,
                created_at=datetime.now().isoformat(timespec="seconds"),
                duration_sec=float(tr.get("duration", 0.0)),
                whisper_model=self.deps.config.whisper_model,
                ollama_model=self.deps.config.ollama_model,
                title=summ.get("title") or "Sem título",
                summary=summ.get("summary", ""),
                key_points=summ.get("key_points", []),
                action_items=summ.get("action_items", []),
                transcript=tr.get("text", ""),
            )
            storage.save(session, self.deps.config.output_dir)
            self.state = "done"
        except Exception as exc:
            self.error = str(exc)
            self.state = "error"


def create_app(deps: Deps) -> FastAPI:
    app = FastAPI(title="Transcritor Local")
    jobs = JobManager(deps)

    @app.post("/api/start")
    def start():
        jobs.start()
        return {"state": jobs.state}

    @app.post("/api/stop")
    def stop():
        job_id = jobs.stop()
        return {"state": jobs.state, "job_id": job_id}

    @app.get("/api/status")
    def status():
        return {"state": jobs.state, "job_id": jobs.last_id, "error": jobs.error}

    @app.get("/api/result/{session_id}")
    def result(session_id: str):
        data = storage.get_session(deps.config.output_dir, session_id)
        if data is None:
            raise HTTPException(status_code=404, detail="Sessão não encontrada")
        return JSONResponse(data)

    @app.get("/api/sessions")
    def sessions():
        return storage.list_sessions(deps.config.output_dir)

    @app.post("/api/open-folder")
    def open_folder():
        import os
        os.startfile(str(deps.config.output_dir))  # Windows: abre o Explorer
        return {"ok": True}

    ui_dir = Path(__file__).resolve().parent.parent / "ui"
    if ui_dir.exists():
        app.mount("/", StaticFiles(directory=str(ui_dir), html=True), name="ui")

    return app


def default_deps(config: Config) -> Deps:
    from .audio_capture import Recorder, open_loopback_stream
    from .transcriber import load_model, transcribe
    from .summarizer import summarize

    model = load_model(config.whisper_model)
    return Deps(
        config=config,
        recorder=Recorder(stream_factory=open_loopback_stream),
        transcribe_fn=lambda wav: transcribe(wav, model, language=config.language),
        summarize_fn=lambda text: summarize(text, config.ollama_model, config.ollama_url),
        executor=ThreadExecutor(),
    )
