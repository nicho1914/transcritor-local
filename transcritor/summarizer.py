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
        f"- {p.get('summary','')}\n"
        f"  Pontos: {'; '.join(p.get('key_points', []))}\n"
        f"  Tarefas: {'; '.join(p.get('action_items', []))}"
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
