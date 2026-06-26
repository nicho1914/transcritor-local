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
    n_chunks = len(chunk_text(long_text, max_chars=1000))
    assert n_chunks > 1
    assert len(calls) == n_chunks + 1  # N map + 1 reduce
    assert "Resumos parciais:" in calls[-1]  # ultimo prompt e o de reduce
    assert "title" in out
