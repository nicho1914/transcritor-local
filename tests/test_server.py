from fastapi.testclient import TestClient
from transcritor.config import Config
from transcritor.server import Deps, SyncExecutor, create_app


class FakeRecorder:
    def __init__(self):
        self._on = False
        self.path = None

    @property
    def is_recording(self):
        return self._on

    def start(self, wav_path):
        self._on = True
        self.path = wav_path

    def stop(self):
        self._on = False
        return self.path


def make_client(tmp_path):
    cfg = Config(recordings_dir=tmp_path / "rec", output_dir=tmp_path / "out")
    cfg.ensure_dirs()
    deps = Deps(
        config=cfg,
        recorder=FakeRecorder(),
        transcribe_fn=lambda wav: {"text": "fala transcrita", "language": "pt", "duration": 3.0},
        summarize_fn=lambda text: {"title": "Titulo", "summary": "Resumo",
                                   "key_points": ["p1"], "action_items": []},
        executor=SyncExecutor(),
    )
    return TestClient(create_app(deps)), deps


def test_full_flow(tmp_path):
    client, deps = make_client(tmp_path)
    assert client.get("/api/status").json()["state"] == "idle"

    assert client.post("/api/start").status_code == 200
    assert client.get("/api/status").json()["state"] == "recording"

    r = client.post("/api/stop").json()
    # SyncExecutor processa na hora -> estado deve ser done
    assert client.get("/api/status").json()["state"] == "done"
    sid = r["job_id"]

    result = client.get(f"/api/result/{sid}").json()
    assert result["title"] == "Titulo"
    assert result["transcript"] == "fala transcrita"

    sessions = client.get("/api/sessions").json()
    assert len(sessions) == 1


def test_start_twice_is_conflict(tmp_path):
    client, _ = make_client(tmp_path)
    client.post("/api/start")
    assert client.post("/api/start").status_code == 409


def test_summary_failure_still_saves_transcript(tmp_path):
    client, deps = make_client(tmp_path)

    def boom(text):
        raise RuntimeError("ollama offline")

    deps.summarize_fn = boom
    client.post("/api/start")
    r = client.post("/api/stop").json()
    assert client.get("/api/status").json()["state"] == "done"
    result = client.get(f"/api/result/{r['job_id']}").json()
    assert result["transcript"] == "fala transcrita"
    assert "indisponível" in result["summary"].lower()


class NoOpExecutor:
    def submit(self, fn):
        pass  # nunca executa -> estado fica em "processing"


def test_start_while_processing_is_conflict(tmp_path):
    cfg = Config(recordings_dir=tmp_path / "rec", output_dir=tmp_path / "out")
    cfg.ensure_dirs()
    deps = Deps(
        config=cfg,
        recorder=FakeRecorder(),
        transcribe_fn=lambda wav: {"text": "x", "language": "pt", "duration": 1.0},
        summarize_fn=lambda text: {"title": "T", "summary": "S", "key_points": [], "action_items": []},
        executor=NoOpExecutor(),
    )
    client = TestClient(create_app(deps))
    client.post("/api/start")
    client.post("/api/stop")  # estado -> "processing" (job nunca roda)
    assert client.get("/api/status").json()["state"] == "processing"
    assert client.post("/api/start").status_code == 409
