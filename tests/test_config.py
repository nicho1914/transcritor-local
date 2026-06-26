from pathlib import Path
from transcritor.config import Config


def test_defaults():
    cfg = Config()
    assert cfg.whisper_model == "small"
    assert cfg.language == "pt"
    assert cfg.ollama_model == "llama3.2:3b"
    assert cfg.ollama_url == "http://localhost:11434"
    assert cfg.host == "127.0.0.1"
    assert isinstance(cfg.port, int)


def test_ensure_dirs_creates_folders(tmp_path):
    cfg = Config(recordings_dir=tmp_path / "rec", output_dir=tmp_path / "out")
    cfg.ensure_dirs()
    assert (tmp_path / "rec").is_dir()
    assert (tmp_path / "out").is_dir()
