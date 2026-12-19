from src.ingestion.pdf_loader import load_all_pdfs_from_dir


def main() -> None:
    summary = load_all_pdfs_from_dir(skip_empty_pages=False)
    print(f"PDFs found: {summary['total_pdfs_found']}")
    print(f"Processed: {summary['processed_count']} | Failed: {summary['failed_count']}")
    print(f"Total pages extracted: {summary['total_pages']}")
    print(f"Saved files: {summary['saved_files']}")


if __name__ == "__main__":
    main()
