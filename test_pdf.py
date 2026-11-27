import fitz
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PDF_DIR = BASE_DIR / "data" / "documents"

pdf_files = list(PDF_DIR.glob("*.pdf"))

if not pdf_files:
    raise FileNotFoundError("PDF not found!")

pdf = fitz.open(pdf_files[0])

total_text = 0
non_empty_pages = 0

for page_number, page in enumerate(pdf):

    text = page.get_text("text").strip()

    if text:
        non_empty_pages += 1
        total_text += len(text)

    if page_number % 50 == 0:
        print(f"Checked page {page_number + 1}")

print("\n========== FINAL REPORT ==========")
print("Total pages:", len(pdf))
print("Pages containing text:", non_empty_pages)
print("Empty pages:", len(pdf) - non_empty_pages)
print("Total extracted characters:", total_text)
print("==================================")

pdf.close()