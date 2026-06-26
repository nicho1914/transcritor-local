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
