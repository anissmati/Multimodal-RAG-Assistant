from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings:
    PROJECT_NAME: str = "Multimodal RAG & Agentic Research Assistant"
    DATA_DIR: Path = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
    RAW_PDF_DIR: Path = DATA_DIR / "raw" / "pdfs"
    RAW_TRANSCRIPTS_DIR: Path = DATA_DIR / "raw" / "transcripts"
    PROCESSED_DIR: Path = DATA_DIR / "processed"

    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-004")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gemini-2.5-flash")

    def ensure_directories(self) -> None:
        for directory in [
            self.RAW_PDF_DIR,
            self.RAW_TRANSCRIPTS_DIR,
            self.PROCESSED_DIR,
        ]:
            directory.mkdir(parents=True, exist_ok=True)


settings = Settings()
