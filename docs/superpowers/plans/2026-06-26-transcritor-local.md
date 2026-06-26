# Transcritor Local — Plano de Implementação

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Construir um app local (Windows) que captura o áudio do sistema, transcreve com `faster-whisper` e resume/organiza os pontos com um LLM local via Ollama, exibindo o resultado numa UI web local.

**Architecture:** App Python único. Um servidor FastAPI sobe em `127.0.0.1`, serve uma página HTML/CSS/JS com botão Iniciar/Parar e orquestra o pipeline: captura (WASAPI loopback) → transcrição (faster-whisper) → resumo (Ollama) → persistência (Markdown + JSON). Cada etapa é um módulo isolado com dependências injetáveis para teste.

**Tech Stack:** Python 3.10+, FastAPI + uvicorn, pyaudiowpatch (WASAPI loopback), numpy, faster-whisper (CTranslate2/CUDA, fallback CPU), Ollama (HTTP local), requests, pytest + httpx.

## Global Constraints

- Plataforma: **Windows 11**. Captura de áudio via **WASAPI loopback** (pyaudiowpatch).
- Processamento **100% local**. Nenhum dado vai para a nuvem.
- Python **3.10+** (usa sintaxe `list[str]`).
- Saída sempre em **português (pt-BR)**.
- Transcrição: modelo padrão **`small`**, idioma forçado **`pt`**, device **`cuda`** com **fallback automático para `cpu`**.
- Resumo: modelo padrão **`llama3.1:8b`** via Ollama em **`http://localhost:11434`**. Se o Ollama estiver fora do ar, **exibir a transcrição mesmo assim** e marcar resumo como indisponível.
- Dependências externas permitidas: `fastapi`, `uvicorn`, `pyaudiowpatch`, `numpy`, `faster-whisper`, `requests`, e dev: `pytest`, `httpx`.
- Todo módulo de I/O externo (áudio, modelo, HTTP) recebe suas dependências por injeção para ser testável sem hardware/serviços.

## File Structure

```
transcritor-local/
├── pyproject.toml              # metadados + deps + config pytest
├── .gitignore
├── README.md
├── main.py                     # entry point: sobe servidor e abre navegador
├── transcritor/
│   ├── __init__.py
│   ├── config.py               # Config (modelos, pastas, host/porta)
│   ├── storage.py              # Session, save/list/get, render markdown
│   ├── summarizer.py           # chunking, prompt, parse, chamada Ollama
│   ├── transcriber.py          # seleção de device, load, transcribe
│   ├── audio_capture.py        # conversão float32→int16, Recorder, stream real
│   └── server.py               # create_app, JobManager, endpoints, estática
├── ui/
│   ├── index.html
│   ├── style.css
│   └── app.js
└── tests/
    ├── test_config.py
    ├── test_storage.py
    ├── test_summarizer.py
    ├── test_transcriber.py
    ├── test_audio_capture.py
    └── test_server.py
```

`recordings/` e `output/` são criadas em runtime e ficam no `.gitignore`.

---

### Task 1: Scaffolding do projeto + `config.py`

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `transcritor/__init__.py`
- Create: `transcritor/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: nada.
- Produces: `Config` dataclass com campos `whisper_model: str`, `language: str`, `ollama_model: str`, `ollama_url: str`, `host: str`, `port: int`, `recordings_dir: Path`, `output_dir: Path`, e método `ensure_dirs() -> None`.

- [ ] **Step 1: Criar `pyproject.toml`**

```toml
[project]
name = "transcritor-local"
version = "0.1.0"
description = "Captura, transcricao e resumo local de audio do sistema"
requires-python = ">=3.10"
dependencies = [
    "fastapi",
    "uvicorn",
    "pyaudiowpatch",
    "numpy",
    "faster-whisper",
    "requests",
]

[project.optional-dependencies]
dev = ["pytest", "httpx"]

[build-system]
requires = ["setuptools>=61"]
build-backend = "setuptools.build_meta"

[tool.setuptools]
packages = ["transcritor"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] **Step 2: Criar `.gitignore`**

```gitignore
__pycache__/
*.pyc
.venv/
venv/
recordings/
output/
*.egg-info/
.pytest_cache/
```

- [ ] **Step 3: Criar `transcritor/__init__.py` (vazio)**

```python
```

- [ ] **Step 4: Escrever o teste que falha**

```python
# tests/test_config.py
from pathlib import Path
from transcritor.config import Config


def test_defaults():
    cfg = Config()
    assert cfg.whisper_model == "small"
    assert cfg.language == "pt"
    assert cfg.ollama_model == "llama3.1:8b"
    assert cfg.ollama_url == "http://localhost:11434"
    assert cfg.host == "127.0.0.1"
    assert isinstance(cfg.port, int)


def test_ensure_dirs_creates_folders(tmp_path):
    cfg = Config(recordings_dir=tmp_path / "rec", output_dir=tmp_path / "out")
    cfg.ensure_dirs()
    assert (tmp_path / "rec").is_dir()
    assert (tmp_path / "out").is_dir()
```

- [ ] **Step 5: Rodar o teste e confirmar que falha**

Run: `pip install -e ".[dev]"` (uma vez) e depois `pytest tests/test_config.py -v`
Expected: FAIL com `ModuleNotFoundError: No module named 'transcritor.config'`

- [ ] **Step 6: Implementar `transcritor/config.py`**

```python
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    whisper_model: str = "small"
    language: str = "pt"
    ollama_model: str = "llama3.1:8b"
    ollama_url: str = "http://localhost:11434"
    host: str = "127.0.0.1"
    port: int = 8765
    recordings_dir: Path = field(default_factory=lambda: BASE_DIR / "recordings")
    output_dir: Path = field(default_factory=lambda: BASE_DIR / "output")

    def ensure_dirs(self) -> None:
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
```

- [ ] **Step 7: Rodar o teste e confirmar que passa**

Run: `pytest tests/test_config.py -v`
Expected: PASS (2 passed)

- [ ] **Step 8: Commit**

```bash
git add pyproject.toml .gitignore transcritor/__init__.py transcritor/config.py tests/test_config.py
git commit -m "feat: scaffolding do projeto e Config"
```

---

### Task 2: `storage.py` (persistência e Markdown)

**Files:**
- Create: `transcritor/storage.py`
- Test: `tests/test_storage.py`

**Interfaces:**
- Consumes: nada de tarefas anteriores.
- Produces:
  - `Session` dataclass: `id: str`, `created_at: str`, `duration_sec: float`, `whisper_model: str`, `ollama_model: str`, `title: str`, `summary: str`, `key_points: list[str]`, `action_items: list[str]`, `transcript: str`.
  - `slugify(text: str, maxlen: int = 40) -> str`
  - `render_markdown(session: Session) -> str`
  - `save(session: Session, output_dir: Path) -> Path` (grava `<id>.md` e `<id>.json`, retorna caminho do `.md`)
  - `list_sessions(output_dir: Path) -> list[dict]` (lê todos os `.json`, ordenado por `created_at` desc)
  - `get_session(output_dir: Path, session_id: str) -> dict | None`

- [ ] **Step 1: Escrever os testes que falham**

```python
# tests/test_storage.py
import json
from transcritor.storage import (
    Session, slugify, render_markdown, save, list_sessions, get_session,
)


def make_session(**over):
    base = dict(
        id="2026-06-26_10-00_reuniao",
        created_at="2026-06-26T10:00:00",
        duration_sec=123.4,
        whisper_model="small",
        ollama_model="llama3.1:8b",
        title="Reuniao de teste",
        summary="Resumo curto.",
        key_points=["ponto a", "ponto b"],
        action_items=["fazer x"],
        transcript="texto completo",
    )
    base.update(over)
    return Session(**base)


def test_slugify():
    assert slugify("Olá, Mundo! Teste") == "ola-mundo-teste"
    assert slugify("a" * 100, maxlen=10) == "a" * 10


def test_render_markdown_contains_sections():
    md = render_markdown(make_session())
    assert "# Reuniao de teste" in md
    assert "## Resumo" in md
    assert "Resumo curto." in md
    assert "## Pontos principais" in md
    assert "- ponto a" in md
    assert "## Itens de ação" in md
    assert "- [ ] fazer x" in md
    assert "## Transcrição completa" in md
    assert "texto completo" in md


def test_render_markdown_omits_action_items_when_empty():
    md = render_markdown(make_session(action_items=[]))
    assert "## Itens de ação" not in md


def test_save_writes_md_and_json(tmp_path):
    s = make_session()
    md_path = save(s, tmp_path)
    assert md_path.exists()
    assert md_path.suffix == ".md"
    assert (tmp_path / f"{s.id}.json").exists()
    data = json.loads((tmp_path / f"{s.id}.json").read_text(encoding="utf-8"))
    assert data["title"] == "Reuniao de teste"


def test_list_and_get(tmp_path):
    save(make_session(id="2026-06-26_09-00_a", created_at="2026-06-26T09:00:00"), tmp_path)
    save(make_session(id="2026-06-26_11-00_b", created_at="2026-06-26T11:00:00"), tmp_path)
    sessions = list_sessions(tmp_path)
    assert len(sessions) == 2
    assert sessions[0]["id"] == "2026-06-26_11-00_b"  # mais recente primeiro
    got = get_session(tmp_path, "2026-06-26_09-00_a")
    assert got["created_at"] == "2026-06-26T09:00:00"
    assert get_session(tmp_path, "nao-existe") is None
```

- [ ] **Step 2: Rodar e confirmar que falha**

Run: `pytest tests/test_storage.py -v`
Expected: FAIL com `ModuleNotFoundError: No module named 'transcritor.storage'`

- [ ] **Step 3: Implementar `transcritor/storage.py`**

```python
import json
import re
import unicodedata
from dataclasses import dataclass, asdict, field
from pathlib import Path


@dataclass
class Session:
    id: str
    created_at: str
    duration_sec: float
    whisper_model: str
    ollama_model: str
    title: str
    summary: str
    key_points: list[str] = field(default_factory=list)
    action_items: list[str] = field(default_factory=list)
    transcript: str = ""


def slugify(text: str, maxlen: int = 40) -> str:
    norm = unicodedata.normalize("NFKD", text)
    norm = norm.encode("ascii", "ignore").decode("ascii")
    norm = norm.lower()
    norm = re.sub(r"[^a-z0-9]+", "-", norm).strip("-")
    return norm[:maxlen].strip("-")


def render_markdown(session: Session) -> str:
    parts = [f"# {session.title}", ""]
    parts += ["## Resumo", "", session.summary, ""]
    parts += ["## Pontos principais", ""]
    parts += [f"- {p}" for p in session.key_points] or ["(nenhum)"]
    parts += [""]
    if session.action_items:
        parts += ["## Itens de ação", ""]
        parts += [f"- [ ] {a}" for a in session.action_items]
        parts += [""]
    parts += ["## Transcrição completa", "", session.transcript, ""]
    return "\n".join(parts)


def save(session: Session, output_dir: Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / f"{session.id}.md"
    json_path = output_dir / f"{session.id}.json"
    md_path.write_text(render_markdown(session), encoding="utf-8")
    json_path.write_text(
        json.dumps(asdict(session), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return md_path


def list_sessions(output_dir: Path) -> list[dict]:
    output_dir = Path(output_dir)
    if not output_dir.exists():
        return []
    out = []
    for jf in output_dir.glob("*.json"):
        out.append(json.loads(jf.read_text(encoding="utf-8")))
    out.sort(key=lambda d: d.get("created_at", ""), reverse=True)
    return out


def get_session(output_dir: Path, session_id: str) -> dict | None:
    jf = Path(output_dir) / f"{session_id}.json"
    if not jf.exists():
        return None
    return json.loads(jf.read_text(encoding="utf-8"))
```

- [ ] **Step 4: Rodar e confirmar que passa**

Run: `pytest tests/test_storage.py -v`
Expected: PASS (5 passed)

- [ ] **Step 5: Commit**

```bash
git add transcritor/storage.py tests/test_storage.py
git commit -m "feat: storage (Session, markdown, save/list/get)"
```

---

### Task 3: `summarizer.py` (chunking, prompt, parse, Ollama)

**Files:**
- Create: `transcritor/summarizer.py`
- Test: `tests/test_summarizer.py`

**Interfaces:**
- Consumes: nada.
- Produces:
  - `chunk_text(text: str, max_chars: int = 6000) -> list[str]`
  - `build_prompt(transcript: str) -> str`
  - `parse_response(raw: str) -> dict` → `{"title", "summary", "key_points", "action_items"}` (tolerante a texto antes/depois do JSON; em falha, retorna o texto cru como `summary`)
  - `summarize(transcript: str, model: str, url: str, generate=...) -> dict` — `generate(prompt: str, model: str, url: str) -> str` é injetável. Para transcrições longas, aplica map-reduce. Retorna o mesmo formato de `parse_response`.
  - `call_ollama(prompt: str, model: str, url: str) -> str` — implementação real (HTTP). Levanta `OllamaError` se indisponível.
  - `OllamaError(Exception)`

- [ ] **Step 1: Escrever os testes que falham**

```python
# tests/test_summarizer.py
import json
from transcritor.summarizer import (
    chunk_text, build_prompt, parse_response, summarize,
)


def test_chunk_short_text_single_chunk():
    assert chunk_text("frase curta", max_chars=100) == ["frase curta"]


def test_chunk_long_text_splits():
    text = ("a" * 50 + "\n\n") * 10  # ~520 chars
    chunks = chunk_text(text, max_chars=120)
    assert len(chunks) > 1
    assert all(len(c) <= 120 for c in chunks)


def test_build_prompt_includes_transcript_and_json_instruction():
    p = build_prompt("conteudo da fala")
    assert "conteudo da fala" in p
    assert "json" in p.lower()


def test_parse_response_clean_json():
    raw = json.dumps({
        "title": "T", "summary": "S",
        "key_points": ["a", "b"], "action_items": ["x"],
    })
    out = parse_response(raw)
    assert out["title"] == "T"
    assert out["key_points"] == ["a", "b"]


def test_parse_response_json_with_surrounding_text():
    raw = "Claro! Aqui esta:\n{\"title\":\"T\",\"summary\":\"S\",\"key_points\":[],\"action_items\":[]}\nObrigado"
    out = parse_response(raw)
    assert out["title"] == "T"
    assert out["summary"] == "S"


def test_parse_response_fallback_on_garbage():
    out = parse_response("nao tem json aqui")
    assert out["summary"] == "nao tem json aqui"
    assert out["key_points"] == []


def test_summarize_short_uses_generate_once():
    calls = []

    def fake_generate(prompt, model, url):
        calls.append(prompt)
        return json.dumps({
            "title": "Titulo", "summary": "Resumo",
            "key_points": ["p1"], "action_items": [],
        })

    out = summarize("texto curto", model="m", url="u", generate=fake_generate)
    assert len(calls) == 1
    assert out["title"] == "Titulo"


def test_summarize_long_does_map_reduce():
    calls = []

    def fake_generate(prompt, model, url):
        calls.append(prompt)
        return json.dumps({
            "title": "T", "summary": "parcial",
            "key_points": ["p"], "action_items": [],
        })

    long_text = ("palavra " * 2000)  # forca multiplos chunks
    out = summarize(long_text, model="m", url="u", generate=fake_generate,
                    chunk_chars=1000)
    assert len(calls) > 1  # 1+ map + 1 reduce
    assert "title" in out
```

- [ ] **Step 2: Rodar e confirmar que falha**

Run: `pytest tests/test_summarizer.py -v`
Expected: FAIL com `ModuleNotFoundError: No module named 'transcritor.summarizer'`

- [ ] **Step 3: Implementar `transcritor/summarizer.py`**

```python
import json
import re

import requests


class OllamaError(Exception):
    pass


def chunk_text(text: str, max_chars: int = 6000) -> list[str]:
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []
    paras = re.split(r"\n\s*\n", text)
    chunks: list[str] = []
    cur = ""
    for para in paras:
        piece = para.strip()
        while len(piece) > max_chars:  # paragrafo gigante: corta no limite
            chunks.append(piece[:max_chars])
            piece = piece[max_chars:]
        if not piece:
            continue
        if len(cur) + len(piece) + 2 <= max_chars:
            cur = f"{cur}\n\n{piece}" if cur else piece
        else:
            if cur:
                chunks.append(cur)
            cur = piece
    if cur:
        chunks.append(cur)
    return chunks


_JSON_INSTRUCTION = (
    "Responda SOMENTE com um objeto JSON valido, sem texto antes ou depois, "
    "no formato exato:\n"
    '{"title": "...", "summary": "...", "key_points": ["..."], '
    '"action_items": ["..."]}\n'
    "Escreva tudo em portugues do Brasil. 'summary' deve ter 2 a 4 frases. "
    "'action_items' so deve conter tarefas reais; se nao houver, use [].\n\n"
)


def build_prompt(transcript: str) -> str:
    return (
        "Voce e um assistente que resume conteudos falados (videos, reunioes).\n"
        + _JSON_INSTRUCTION
        + "Transcricao:\n"
        + transcript
    )


def _build_reduce_prompt(partials: list[dict]) -> str:
    joined = "\n\n".join(
        f"- {p.get('summary','')}\n  Pontos: {'; '.join(p.get('key_points', []))}"
        for p in partials
    )
    return (
        "Voce recebeu resumos parciais de pedacos de um mesmo conteudo.\n"
        "Combine-os em um unico resultado coeso, sem repeticoes.\n"
        + _JSON_INSTRUCTION
        + "Resumos parciais:\n"
        + joined
    )


def parse_response(raw: str) -> dict:
    fallback = {"title": "Sem título", "summary": raw.strip(),
                "key_points": [], "action_items": []}
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end < start:
        return fallback
    try:
        data = json.loads(raw[start:end + 1])
    except json.JSONDecodeError:
        return fallback
    return {
        "title": str(data.get("title") or "Sem título"),
        "summary": str(data.get("summary") or ""),
        "key_points": [str(x) for x in data.get("key_points", []) if str(x).strip()],
        "action_items": [str(x) for x in data.get("action_items", []) if str(x).strip()],
    }


def call_ollama(prompt: str, model: str, url: str) -> str:
    try:
        resp = requests.post(
            f"{url}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False,
                  "options": {"temperature": 0.2}},
            timeout=600,
        )
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise OllamaError(str(exc)) from exc
    return resp.json().get("response", "")


def summarize(transcript: str, model: str, url: str,
              generate=call_ollama, chunk_chars: int = 6000) -> dict:
    chunks = chunk_text(transcript, max_chars=chunk_chars)
    if not chunks:
        return {"title": "Sem título", "summary": "", "key_points": [], "action_items": []}
    if len(chunks) == 1:
        return parse_response(generate(build_prompt(chunks[0]), model, url))
    partials = [parse_response(generate(build_prompt(c), model, url)) for c in chunks]
    return parse_response(generate(_build_reduce_prompt(partials), model, url))
```

- [ ] **Step 4: Rodar e confirmar que passa**

Run: `pytest tests/test_summarizer.py -v`
Expected: PASS (8 passed)

- [ ] **Step 5: Commit**

```bash
git add transcritor/summarizer.py tests/test_summarizer.py
git commit -m "feat: summarizer (chunk, prompt, parse, ollama, map-reduce)"
```

---

### Task 4: `transcriber.py` (seleção de device + transcrição)

**Files:**
- Create: `transcritor/transcriber.py`
- Test: `tests/test_transcriber.py`

**Interfaces:**
- Consumes: nada.
- Produces:
  - `select_device(cuda_available=...) -> tuple[str, str]` — `cuda_available() -> bool` injetável; retorna `("cuda", "float16")` ou `("cpu", "int8")`.
  - `segments_to_text(segments) -> str` — junta `.text` de cada segmento, com espaço e strip.
  - `transcribe(wav_path: str, model, language: str = "pt") -> dict` — `model.transcribe(...)` injetável; retorna `{"text", "language", "duration"}`.
  - `load_model(model_size: str, device: str | None = None, compute_type: str | None = None)` — fábrica real (faster-whisper). Não testada unitariamente.

- [ ] **Step 1: Escrever os testes que falham**

```python
# tests/test_transcriber.py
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
```

- [ ] **Step 2: Rodar e confirmar que falha**

Run: `pytest tests/test_transcriber.py -v`
Expected: FAIL com `ModuleNotFoundError: No module named 'transcritor.transcriber'`

- [ ] **Step 3: Implementar `transcritor/transcriber.py`**

```python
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
        device, compute_type = select_device()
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
```

- [ ] **Step 4: Rodar e confirmar que passa**

Run: `pytest tests/test_transcriber.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add transcritor/transcriber.py tests/test_transcriber.py
git commit -m "feat: transcriber (device select + transcribe)"
```

---

### Task 5: `audio_capture.py` (conversão + Recorder)

**Files:**
- Create: `transcritor/audio_capture.py`
- Test: `tests/test_audio_capture.py`

**Interfaces:**
- Consumes: nada.
- Produces:
  - `float32_to_int16(buf: bytes) -> bytes` — converte amostras float32 [-1,1] para PCM int16.
  - `write_wav(path, frames: list[bytes], rate: int, channels: int) -> None` — grava WAV PCM16.
  - `Recorder(stream_factory)` — `stream_factory() -> stream` com atributos `rate: int`, `channels: int` e métodos `read(n_frames) -> bytes` (float32) e `close()`. Métodos: `start(wav_path) -> None`, `stop() -> str` (retorna o caminho), `is_recording -> bool`.
  - `open_loopback_stream()` — fábrica real (pyaudiowpatch). Não testada unitariamente.

- [ ] **Step 1: Escrever os testes que falham**

```python
# tests/test_audio_capture.py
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
    def __init__(self, n_reads):
        self.rate = 16000
        self.channels = 1
        self._left = n_reads
        self.closed = False

    def read(self, n_frames):
        if self._left <= 0:
            return b""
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
```

- [ ] **Step 2: Rodar e confirmar que falha**

Run: `pytest tests/test_audio_capture.py -v`
Expected: FAIL com `ModuleNotFoundError: No module named 'transcritor.audio_capture'`

- [ ] **Step 3: Implementar `transcritor/audio_capture.py`**

```python
import threading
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
        frames: list[bytes] = []
        try:
            while not self._stop.is_set():
                data = self._stream.read(CHUNK)
                if not data:
                    break
                frames.append(float32_to_int16(data))
        finally:
            write_wav(self._path, frames, self._stream.rate, self._stream.channels)

    def stop(self) -> str:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
        if self._stream is not None:
            self._stream.close()
        return self._path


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

    def read(self, n_frames: int) -> bytes:
        return self._stream.read(n_frames, exception_on_overflow=False)

    def close(self) -> None:
        self._stream.stop_stream()
        self._stream.close()
        self._pa.terminate()


def open_loopback_stream() -> _LoopbackStream:
    return _LoopbackStream()
```

- [ ] **Step 4: Rodar e confirmar que passa**

Run: `pytest tests/test_audio_capture.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add transcritor/audio_capture.py tests/test_audio_capture.py
git commit -m "feat: audio_capture (float32->int16, write_wav, Recorder, WASAPI)"
```

---

### Task 6: `server.py` (orquestração + endpoints)

**Files:**
- Create: `transcritor/server.py`
- Test: `tests/test_server.py`

**Interfaces:**
- Consumes: `Config`, `Session`, `storage.save/list_sessions/get_session`, `Recorder`, `transcribe`, `summarize`.
- Produces:
  - `Deps` dataclass: `config`, `recorder`, `transcribe_fn`, `summarize_fn`, `executor` (callable `submit(fn) -> None`).
  - `SyncExecutor` (roda na hora) e `ThreadExecutor` (roda em thread).
  - `JobManager(deps)` com `state -> str` ("idle"|"recording"|"processing"|"done"|"error"), `last_id`, `error`, e métodos `start()`, `stop()`, `_process(wav_path)`.
  - `create_app(deps) -> FastAPI` com rotas: `POST /api/start`, `POST /api/stop`, `GET /api/status`, `GET /api/result/{id}`, `GET /api/sessions`, `POST /api/open-folder` (abre a pasta de saída no Explorer; I/O fino, verificado manualmente, sem teste unitário), e estática em `/`.
  - `default_deps(config) -> Deps` (fios reais).

- [ ] **Step 1: Escrever os testes que falham**

```python
# tests/test_server.py
import time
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
```

- [ ] **Step 2: Rodar e confirmar que falha**

Run: `pytest tests/test_server.py -v`
Expected: FAIL com `ModuleNotFoundError: No module named 'transcritor.server'`

- [ ] **Step 3: Implementar `transcritor/server.py`**

```python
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
        if self.state == "recording":
            raise HTTPException(status_code=409, detail="Já está gravando")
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
```

- [ ] **Step 4: Rodar e confirmar que passa**

Run: `pytest tests/test_server.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Rodar a suíte inteira**

Run: `pytest -v`
Expected: PASS (todos os testes das Tasks 1-6)

- [ ] **Step 6: Commit**

```bash
git add transcritor/server.py tests/test_server.py
git commit -m "feat: server (JobManager, endpoints, deps reais)"
```

---

### Task 7: UI web + entry point `main.py`

**Files:**
- Create: `ui/index.html`
- Create: `ui/style.css`
- Create: `ui/app.js`
- Create: `main.py`

**Interfaces:**
- Consumes: endpoints da Task 6 (`/api/start`, `/api/stop`, `/api/status`, `/api/result/{id}`, `/api/sessions`).
- Produces: app executável via `python main.py`.

- [ ] **Step 1: Criar `ui/index.html`**

```html
<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Transcritor Local</title>
  <link rel="stylesheet" href="/style.css" />
</head>
<body>
  <main class="container">
    <h1>Transcritor Local</h1>
    <section class="controls">
      <button id="toggle" class="btn">Iniciar gravação</button>
      <span id="status" class="status">Pronto</span>
      <span id="timer" class="timer">00:00</span>
    </section>
    <section id="result" class="result hidden">
      <div class="result-actions">
        <button id="copy" class="btn-sm">Copiar</button>
        <button id="open-folder" class="btn-sm">Abrir pasta</button>
      </div>
      <h2 id="r-title"></h2>
      <h3>Resumo</h3>
      <p id="r-summary"></p>
      <h3>Pontos principais</h3>
      <ul id="r-points"></ul>
      <h3>Transcrição completa</h3>
      <pre id="r-transcript"></pre>
    </section>
    <section class="history">
      <h3>Sessões anteriores</h3>
      <ul id="sessions"></ul>
    </section>
  </main>
  <script src="/app.js"></script>
</body>
</html>
```

- [ ] **Step 2: Criar `ui/style.css`**

```css
:root { --bg:#0f1115; --card:#171a21; --fg:#e7e9ee; --muted:#8b90a0; --accent:#4f7cff; }
* { box-sizing: border-box; }
body { margin:0; font-family: system-ui, sans-serif; background:var(--bg); color:var(--fg); }
.container { max-width: 820px; margin: 0 auto; padding: 32px 20px; }
h1 { font-size: 28px; }
.controls { display:flex; align-items:center; gap:16px; margin: 24px 0; }
.btn { background:var(--accent); color:#fff; border:0; border-radius:10px;
  padding:14px 22px; font-size:16px; cursor:pointer; }
.btn.recording { background:#e0455e; }
.btn:disabled { opacity:.6; cursor:default; }
.status { color:var(--muted); }
.timer { margin-left:auto; font-variant-numeric: tabular-nums; color:var(--muted); }
.result, .history { background:var(--card); border-radius:12px; padding:20px; margin-top:20px; }
.hidden { display:none; }
pre { white-space: pre-wrap; word-wrap: break-word; color:var(--muted); }
#sessions li { cursor:pointer; padding:6px 0; color:var(--accent); }
.result-actions { display:flex; gap:10px; justify-content:flex-end; }
.btn-sm { background:transparent; color:var(--accent); border:1px solid var(--accent);
  border-radius:8px; padding:6px 12px; cursor:pointer; font-size:13px; }
```

- [ ] **Step 3: Criar `ui/app.js`**

```javascript
const $ = (id) => document.getElementById(id);
let recording = false, pollTimer = null, timerTimer = null, seconds = 0;

async function api(path, method = "GET") {
  const r = await fetch(path, { method });
  return r.json();
}

function fmt(s) {
  const m = String(Math.floor(s / 60)).padStart(2, "0");
  const ss = String(s % 60).padStart(2, "0");
  return `${m}:${ss}`;
}

function startTimer() {
  seconds = 0; $("timer").textContent = "00:00";
  timerTimer = setInterval(() => { seconds++; $("timer").textContent = fmt(seconds); }, 1000);
}
function stopTimer() { clearInterval(timerTimer); }

async function onToggle() {
  if (!recording) {
    await api("/api/start", "POST");
    recording = true;
    $("toggle").textContent = "Parar";
    $("toggle").classList.add("recording");
    $("status").textContent = "🔴 Gravando…";
    startTimer();
  } else {
    const r = await api("/api/stop", "POST");
    recording = false; stopTimer();
    $("toggle").textContent = "Iniciar gravação";
    $("toggle").classList.remove("recording");
    $("toggle").disabled = true;
    $("status").textContent = "⏳ Processando…";
    pollStatus(r.job_id);
  }
}

function pollStatus(jobId) {
  pollTimer = setInterval(async () => {
    const s = await api("/api/status");
    if (s.state === "done") {
      clearInterval(pollTimer);
      $("status").textContent = "✅ Pronto";
      $("toggle").disabled = false;
      showResult(jobId);
      loadSessions();
    } else if (s.state === "error") {
      clearInterval(pollTimer);
      $("status").textContent = "❌ Erro: " + (s.error || "");
      $("toggle").disabled = false;
    }
  }, 1000);
}

let currentResult = null;

async function showResult(id) {
  const d = await api(`/api/result/${id}`);
  currentResult = d;
  $("r-title").textContent = d.title;
  $("r-summary").textContent = d.summary;
  $("r-points").innerHTML = (d.key_points || []).map((p) => `<li>${p}</li>`).join("");
  $("r-transcript").textContent = d.transcript;
  $("result").classList.remove("hidden");
}

function resultAsText(d) {
  const pts = (d.key_points || []).map((p) => `- ${p}`).join("\n");
  return `# ${d.title}\n\n## Resumo\n${d.summary}\n\n## Pontos principais\n${pts}\n\n## Transcrição\n${d.transcript}`;
}

async function loadSessions() {
  const list = await api("/api/sessions");
  $("sessions").innerHTML = list
    .map((s) => `<li data-id="${s.id}">${s.created_at} — ${s.title}</li>`)
    .join("");
  document.querySelectorAll("#sessions li").forEach((li) =>
    li.addEventListener("click", () => showResult(li.dataset.id)));
}

$("toggle").addEventListener("click", onToggle);
$("copy").addEventListener("click", async () => {
  if (!currentResult) return;
  await navigator.clipboard.writeText(resultAsText(currentResult));
  $("copy").textContent = "Copiado!";
  setTimeout(() => ($("copy").textContent = "Copiar"), 1500);
});
$("open-folder").addEventListener("click", () => api("/api/open-folder", "POST"));
loadSessions();
```

- [ ] **Step 4: Criar `main.py`**

```python
import threading
import webbrowser

import uvicorn

from transcritor.config import Config
from transcritor.server import create_app, default_deps


def main() -> None:
    cfg = Config()
    cfg.ensure_dirs()
    print("Carregando modelo de transcrição (pode demorar na 1ª vez)…")
    app = create_app(default_deps(cfg))
    url = f"http://{cfg.host}:{cfg.port}"
    threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    print(f"Abrindo {url}")
    uvicorn.run(app, host=cfg.host, port=cfg.port)


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Smoke test manual da UI (sem áudio real)**

Inicie temporariamente um servidor com deps falsos para validar a UI:
Run: `python main.py` (vai carregar o modelo real; se ainda não tiver baixado, pode demorar). Para apenas validar a página sem modelo, pule para a Task 8 (verificação ponta a ponta).
Expected: navegador abre em `http://127.0.0.1:8765` mostrando o título "Transcritor Local" e o botão.

- [ ] **Step 6: Commit**

```bash
git add ui/index.html ui/style.css ui/app.js main.py
git commit -m "feat: UI web local + entry point main.py"
```

---

### Task 8: README + verificação ponta a ponta

**Files:**
- Create: `README.md`

**Interfaces:**
- Consumes: tudo.
- Produces: instruções de instalação e checklist de verificação manual.

- [ ] **Step 1: Criar `README.md`**

````markdown
# Transcritor Local

Captura o áudio do sistema (Windows/WASAPI), transcreve com faster-whisper e
resume com um LLM local via Ollama. 100% local, sem custo recorrente.

## Pré-requisitos

1. Python 3.10+
2. [Ollama](https://ollama.com) instalado e rodando, com um modelo:
   ```
   ollama pull llama3.1:8b
   ```
3. (Opcional, para acelerar) Drivers/bibliotecas CUDA para a GPU NVIDIA.
   Sem isso, a transcrição roda na CPU (mais lenta).

## Instalação

```
pip install -e ".[dev]"
```

## Uso

```
python main.py
```

O navegador abre em http://127.0.0.1:8765. Clique em **Iniciar gravação**,
toque o vídeo/áudio, clique em **Parar**. A transcrição + resumo aparecem na
página e são salvos em `output/`.

## Testes

```
pytest -v
```
````

- [ ] **Step 2: Verificação ponta a ponta (manual)**

Checklist:
1. `ollama serve` rodando e `ollama list` mostra `llama3.1:8b`.
2. `python main.py` abre o navegador sem erros no console.
3. Toque um vídeo curto (~30s) em português. Clique Iniciar → Parar.
4. Status passa por "🔴 Gravando" → "⏳ Processando" → "✅ Pronto".
5. Aparece título, resumo, pontos e transcrição coerentes com o áudio.
6. Existe um `.md` e um `.json` novos em `output/`.
7. Recarregar a página mostra a sessão na lista "Sessões anteriores".

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "docs: README e checklist de verificação"
```

---

## Notas de execução

- A **primeira** transcrição baixa o modelo Whisper (`small` ≈ 460 MB) — leva um tempo.
- Se a GPU não inicializar, `load_model` cai para CPU automaticamente; a transcrição funciona, só mais lenta.
- Se o Ollama estiver desligado, a transcrição é salva mesmo assim com aviso de resumo indisponível.
- A captura pega o **dispositivo de saída padrão** do Windows. Garanta que o áudio do vídeo está saindo por ele.
