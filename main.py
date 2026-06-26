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
