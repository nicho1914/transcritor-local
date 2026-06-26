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


def test_render_markdown_key_points_empty_shows_fallback():
    md = render_markdown(make_session(key_points=[]))
    assert "## Pontos principais" in md
    assert "(nenhum)" in md


def test_save_writes_md_and_json(tmp_path):
    s = make_session()
    md_path = save(s, tmp_path)
    assert md_path.exists()
    assert md_path.suffix == ".md"
    assert (tmp_path / f"{s.id}.json").exists()
    data = json.loads((tmp_path / f"{s.id}.json").read_text(encoding="utf-8"))
    assert data["title"] == "Reuniao de teste"


def test_save_get_utf8_roundtrip(tmp_path):
    s = make_session(
        title="Reunião de Produção",
        summary="Decisão sobre ação corretiva",
    )
    save(s, tmp_path)
    got = get_session(tmp_path, s.id)
    assert got["title"] == "Reunião de Produção"
    assert got["summary"] == "Decisão sobre ação corretiva"
    md = (tmp_path / f"{s.id}.md").read_text(encoding="utf-8")
    assert "Reunião de Produção" in md
    assert "Decisão sobre ação corretiva" in md


def test_list_and_get(tmp_path):
    save(make_session(id="2026-06-26_09-00_a", created_at="2026-06-26T09:00:00"), tmp_path)
    save(make_session(id="2026-06-26_11-00_b", created_at="2026-06-26T11:00:00"), tmp_path)
    sessions = list_sessions(tmp_path)
    assert len(sessions) == 2
    assert sessions[0]["id"] == "2026-06-26_11-00_b"  # mais recente primeiro
    got = get_session(tmp_path, "2026-06-26_09-00_a")
    assert got["created_at"] == "2026-06-26T09:00:00"
    assert get_session(tmp_path, "nao-existe") is None
