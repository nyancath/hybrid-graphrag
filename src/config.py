from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=Path(__file__).parent.parent / ".env", 
        env_file_encoding="utf-8",
        extra="ignore"
    )
    SRC_DIR: Path = Path(__file__).parent
    DATA_DIR: Path = SRC_DIR / "build_graph" / "data"


settings = Settings()