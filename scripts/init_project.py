from config.settings import settings


def main() -> None:
    settings.ensure_directories()
    print(f"Initialized project: {settings.PROJECT_NAME}")
    print(f"PDF input folder: {settings.RAW_PDF_DIR}")
    print(f"Processed data folder: {settings.PROCESSED_DIR}")
    print(f"Gemini API key configured: {bool(settings.GEMINI_API_KEY)}")


if __name__ == "__main__":
    main()
