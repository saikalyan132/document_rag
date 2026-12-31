import os
import sys
from pypdf import PdfReader


def clean_text(text):
    return " ".join(text.split())


def load_pdf(file):
    name = os.path.basename(getattr(file, "name", str(file)))
    pages = []

    try:
        reader = PdfReader(file)
        for number, page in enumerate(reader.pages, start=1):
            text = clean_text(page.extract_text() or "")
            if text:
                pages.append({"text": text, "source": name, "page": number})
    except Exception as error:
        raise ValueError(f"Could not read {name}. Is it a valid, unlocked PDF?") from error

    if not pages:
        raise ValueError(f"No text found in {name}. It may be empty or scanned.")

    return pages


if __name__ == "__main__":
    result = load_pdf(sys.argv[1])
    print("Pages with text:", len(result))
    print("Source:", result[0]["source"])
    print("Page:", result[0]["page"])
    print("Preview:", result[0]["text"][:200])
    