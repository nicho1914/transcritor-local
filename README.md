# Transcritor Local

Captura o áudio do sistema (Windows/WASAPI), transcreve com faster-whisper e
resume com um LLM local via Ollama. 100% local, sem custo recorrente.

## Pré-requisitos

1. Python 3.10+
2. [Ollama](https://ollama.com) instalado e rodando, com um modelo:
   ```
   ollama pull llama3.2:3b
   ```
   (modelo padrão; cabe inteiro em GPUs de 4 GB. Para resumo de maior qualidade,
   use `ollama pull llama3.1:8b` e ajuste `ollama_model` em `transcritor/config.py`.)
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

## Verificação ponta a ponta (manual)

Após instalar e configurar, realize esta checklist:

1. `ollama serve` rodando e `ollama list` mostra `llama3.2:3b`.
2. `python main.py` abre o navegador sem erros no console.
3. Toque um vídeo curto (~30s) em português. Clique Iniciar → Parar.
4. Status passa por "🔴 Gravando" → "⏳ Processando" → "✅ Pronto".
5. Aparece título, resumo, pontos e transcrição coerentes com o áudio.
6. Existe um `.md` e um `.json` novos em `output/`.
7. Recarregar a página mostra a sessão na lista "Sessões anteriores".

## Notas

- A **primeira** transcrição baixa o modelo Whisper (`small` ≈ 460 MB) — leva um tempo.
- Se a GPU não inicializar, `load_model` cai para CPU automaticamente; a transcrição funciona, só mais lenta.
- Se o Ollama estiver desligado, a transcrição é salva mesmo assim com aviso de resumo indisponível.
- A captura pega o **dispositivo de saída padrão** do Windows. Garanta que o áudio do vídeo está saindo por ele.
- A gravação é feita na **taxa de amostragem e nos canais nativos** do dispositivo (normalmente 44.1/48 kHz, estéreo). O `faster-whisper` faz **downmix para mono e resample para 16 kHz** internamente — então o `.wav` em `recordings/` fica em taxa cheia, mas a transcrição funciona normalmente.
- Os `.wav` brutos ficam acumulando em `recordings/` (não há limpeza automática nesta versão); apague manualmente se quiser liberar espaço.

## Limitações conhecidas (v0.1)

- Se a captura de áudio falhar **no meio** da gravação (erro raro no dispositivo WASAPI), a thread encerra e grava um `.wav` parcial, mas a interface pode ficar presa em "🔴 Gravando". Recarregue a página / reinicie o app para se recuperar.
- Sem diarização (não identifica "quem falou") e sem legenda ao vivo — apenas transcrição + resumo ao final.
