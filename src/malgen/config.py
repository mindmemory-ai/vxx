from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)


class DecompiledTarget(BaseModel):
    enabled: bool = True
    model: str = "Qwen/Qwen2.5-Coder-3B"
    params_b: float = 3.09
    data_source: Literal["pipeline", "corpus"] = "pipeline"
    corpus_path: Optional[str] = None
    corpus_dir: str = "./corpus"
    include_benign: bool = False


class SourceTarget(BaseModel):
    enabled: bool = True
    model: str = "Qwen/Qwen2.5-Coder-3B"
    params_b: float = 3.09
    corpus_dir: str = "./source_corpus"


class TrainConfig(BaseModel):
    method: Literal["chunkft", "lora", "full_ds"] = "chunkft"
    chunk_num: int = 8
    chunk_update_interval: int = 1
    seq_len: int = 2048
    lr: float = 1.5e-5
    epochs: int = 3
    fp16: bool = True
    batch_size: int = 1
    max_steps: Optional[int] = None
    timeout_s: Optional[int] = None


class HardwareConfig(BaseModel):
    ram_gb: int = 48
    vram_gb: int = 24


class AVConfig(BaseModel):
    backend: Literal["clamav", "virustotal"] = "clamav"
    clamscan_bin: str = "clamscan"
    vt_api_key: Optional[str] = None


class DecompileConfig(BaseModel):
    engine: Literal["ghidra", "claude"] = "ghidra"
    decompile_benign: bool = True
    timeout_s: int = 300
    ghidra_headless_bin: str = "analyzeHeadless"
    ghidra_project_dir: str = "./ghidra_projects"
    script_path: str = "./scripts/ghidra_export_c.py"
    claude_bin: str = "claude"
    rea_skill: str = "rea"
    java_home: Optional[str] = None


class IngestConfig(BaseModel):
    input_type: Literal["auto", "single", "archive", "torrent"] = "auto"
    download_dir: str = "./downloads"
    extract_dir: str = "./extract"
    max_archive_size_gb: int = 50
    min_free_disk_gb: int = 100
    torrent_client: str = "aria2c"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MALGEN_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    decompiled: DecompiledTarget = DecompiledTarget()
    source: SourceTarget = SourceTarget()
    train: TrainConfig = TrainConfig()
    hardware: HardwareConfig = HardwareConfig()
    db_url: str = "sqlite:///./vxx.db"
    av: AVConfig = AVConfig()
    decompile: DecompileConfig = DecompileConfig()
    ingest: IngestConfig = IngestConfig()
    inbox_dir: str = "./inbox"
    store_dir: str = "./store"
    output_dir: str = "./outputs"
    chunkft_dir: str = "./third_party/chunk"
    auth_token: Optional[str] = None


def load_config(path: Path) -> Settings:
    """Load settings from a YAML file, with `MALGEN_*` env vars taking
    precedence over the file (env > yaml > defaults)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"config file not found: {path}")

    class _WithYaml(Settings):
        @classmethod
        def settings_customise_sources(
            cls,
            settings_cls: type[BaseSettings],
            init_settings: PydanticBaseSettingsSource,
            env_settings: PydanticBaseSettingsSource,
            dotenv_settings: PydanticBaseSettingsSource,
            file_secret_settings: PydanticBaseSettingsSource,
        ) -> tuple[PydanticBaseSettingsSource, ...]:
            return (
                init_settings,
                env_settings,
                YamlConfigSettingsSource(settings_cls, yaml_file=path),
                dotenv_settings,
                file_secret_settings,
            )

    return _WithYaml()
