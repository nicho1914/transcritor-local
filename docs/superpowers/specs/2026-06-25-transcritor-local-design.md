# Transcritor Local — Documento de Design

**Data:** 2026-06-25
**Status:** Aprovado para planejamento

## Objetivo

Ferramenta pessoal, **100% local e gratuita**, que faz o que o "AI Meeting Notes" do Notion faz, sem assinatura mensal:

1. **Captura** o áudio que está tocando no computador (qualquer app — vídeos, calls, plataformas com login).
2. **Transcreve** a fala.
3. **Resume com IA** e **organiza os pontos principais** de forma estruturada.

Motivação: o Notion cobra assinatura mensal por pessoa (plano Business). Uma ferramenta própria rodando no PC do usuário tem **custo recorrente zero** e mantém todo o áudio privado (offline).

## Restrições e decisões

- **Plataforma:** Windows 11 (Pro). Captura de áudio do sistema via **WASAPI loopback** (nativo do Windows, sem driver de áudio virtual).
- **Privacidade/custo:** processamento **totalmente local**. Nada vai para a nuvem.
- **Fluxo principal:** gravar → transcrição completa → resumo (batch). Legenda ao vivo NÃO faz parte do escopo inicial (possível extensão futura).
- **Interface:** app simples com botão **Iniciar/Parar**, servido como **UI web local** (backend Python + página HTML/CSS no navegador). Escolhido por aproveitar o domínio de HTML/CSS do usuário e ser fácil de deixar bonito.
- **Hardware-alvo (PC do usuário):** Intel i7-11370H (4c/8t), 16 GB RAM, **NVIDIA GTX 1650 (4 GB)** + Intel Iris Xe.

## Arquitetura

App Python local. Ao iniciar, sobe um servidor em `127.0.0.1:<porta>` e abre a página no navegador. Todo o processamento roda na máquina do usuário.

```
[Iniciar] → captura áudio do sistema (WASAPI loopback) → grava .wav
   → faster-whisper (GPU/CUDA) transcreve → Ollama (LLM local) resume + organiza pontos
   → salva resultado (.md + .json) e mostra na página
```

### Componentes (cada um com uma responsabilidade)

| Módulo | Responsabilidade | Interface | Depende de |
|---|---|---|---|
| `audio_capture.py` | Gravar o som do sistema para um `.wav` | `start()`, `stop() -> wav_path` | pyaudiowpatch (WASAPI loopback) |
| `transcriber.py` | Transcrever áudio em texto | `transcribe(wav_path) -> {text, segments, language}` | faster-whisper (CUDA, fallback CPU) |
| `summarizer.py` | Resumir e organizar pontos | `summarize(text) -> {title, summary, key_points, action_items}` | Ollama (API HTTP local) |
| `storage.py` | Persistir resultado e listar histórico | `save(result) -> id`, `list()`, `get(id)` | sistema de arquivos |
| `server.py` | Orquestrar; expor API; servir UI | endpoints `/start` `/stop` `/status` `/result/{id}` `/sessions` | FastAPI + uvicorn |
| `ui/` | Página com botão, status e resultado | `index.html` + CSS + JS | — |
| `config.py` | Configurações | constantes/leitura de arquivo | — |

### Fluxo de dados

1. **Iniciar** → `POST /start` → `audio_capture.start()` grava em `recordings/<id>.wav`. UI mostra "🔴 Gravando…" + cronômetro.
2. **Parar** → `POST /stop` → para a gravação e dispara um job em segundo plano: `transcribe` → `summarize` → `storage.save`. UI mostra "⏳ Processando…" e consulta `/status` em intervalos.
3. **Pronto** → `/status` retorna concluído + id. UI busca `/result/{id}` e renderiza resumo, pontos e transcrição. O `.md` fica salvo em `output/`.

## Modelos de IA

### Transcrição — `faster-whisper`
- Modelo padrão: **`small`** (bom equilíbrio para pt-BR; rápido na GTX 1650). Configurável para `medium`.
- Idioma: forçado **`pt`** por padrão; opção de detecção automática.
- Execução: **GPU (CUDA)**; **fallback automático para CPU** se CUDA indisponível.

### Resumo — `Ollama` (LLM local)
- Modelo recomendado: **`llama3.1:8b`** (bom em português; divide entre GPU 4 GB e CPU/RAM).
- Alternativa leve/rápida: **`llama3.2:3b`** (cabe na GPU, mais veloz). Configurável.
- **Vídeos longos:** transcrição é quebrada em pedaços e resumida em duas etapas (map-reduce: resumo dos pedaços → resumo final) para não estourar o contexto do modelo.

### Formato do resultado (pt-BR)

```markdown
# <título/tema>

## Resumo
2–4 parágrafos curtos.

## Pontos principais
- ponto 1
- ponto 2

## Itens de ação / tarefas (se houver)
- [ ] algo a fazer
```

A seção "Itens de ação" é **opcional**: só aparece quando o modelo identifica tarefas.

## Saída e persistência

- Por sessão: `output/AAAA-MM-DD_HH-MM_titulo.md` (transcrição + resumo + pontos).
- Metadados em `.json` ao lado (data, duração, modelo usado) para montar o histórico.
- `.wav` bruto fica em `recordings/` (pode ser limpo periodicamente).

## Interface (UI web local)

- Botão grande **Iniciar / Parar** com indicador de status (🔴 Gravando / ⏳ Processando / ✅ Pronto) e cronômetro.
- Áreas: **Resumo**, **Pontos principais**, **Transcrição completa**.
- Ações: **Copiar** e **Abrir pasta**.
- Lista de **sessões anteriores** (clicar reabre o resultado).
- CSS limpo e estilizável pelo usuário.

## Tratamento de erros

- Sem dispositivo de loopback → mensagem com instruções.
- **Ollama fora do ar** → exibe a transcrição mesmo assim; avisa "resumo indisponível, inicie o Ollama".
- GPU/CUDA indisponível → fallback para CPU com aviso.
- Áudio mudo/muito curto → "nenhum áudio detectado".
- Transcrição muito longa → tratada pelo map-reduce no resumo.

## Pré-requisitos / setup

- Python 3.10+.
- `pip install`: `fastapi`, `uvicorn`, `pyaudiowpatch`, `faster-whisper`, `requests`.
- **Ollama** instalado + modelo baixado (`ollama pull llama3.1:8b`).
- **Maior risco de setup:** habilitar a GPU no faster-whisper no Windows (libs CUDA/cuDNN). Mitigação: começar na **CPU** (funciona, mais lento) e ativar a GPU depois — não é bloqueante.

## Testes

- Testes unitários por módulo, com `transcriber`/`summarizer` mockados.
- Teste de fumaça com um `.wav` curto de exemplo.
- Teste ponta a ponta manual: tocar um vídeo curto, Iniciar/Parar, conferir a saída.

## Fora de escopo (por enquanto)

- Legenda/transcrição ao vivo (tempo real).
- Diarização (identificar "quem falou").
- Captura de vídeo/tela (apenas áudio).
- Empacotar como `.exe` instalável (pode vir depois).
