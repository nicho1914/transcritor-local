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
