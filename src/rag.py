from pathlib import Path
import re

from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DATA_FOLDER = Path(__file__).resolve().parent.parent / "data"
passages = []
citations = []

for path in sorted(DATA_FOLDER.rglob("*")):
    if not path.is_file():
        continue

    if path.suffix.lower() in {".md", ".txt", ".markdown"}:
        section = "Introduction"
        lines = []

        for line in path.read_text(encoding="utf-8").splitlines():
            heading = re.match(r"^#{1,6}\s+(.+)$", line)

            if heading:
                text = " ".join(lines).strip()
                if text:
                    passages.append(text)
                    citations.append(
                        f"{path.relative_to(DATA_FOLDER)} - {section}"
                    )
                section = heading.group(1)
                lines = []
            else:
                lines.append(line)

        text = " ".join(lines).strip()
        if text:
            passages.append(text)
            citations.append(f"{path.relative_to(DATA_FOLDER)} - {section}")

    elif path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                passages.append(text)
                citations.append(
                    f"{path.relative_to(DATA_FOLDER)} - Page {page_number}"
                )

if not passages:
    print("No searchable documents found in the data folder.")
else:
    query = input("What would you like to find? ")

    vectorizer = TfidfVectorizer(stop_words="english")
    document_vectors = vectorizer.fit_transform(passages)
    query_vector = vectorizer.transform([query])
    scores = cosine_similarity(query_vector, document_vectors).flatten()

    matches = [i for i in scores.argsort()[::-1] if scores[i] > 0][:3]

    if not matches:
        print("No matching evidence found.")
    else:
        for i in matches:
            print(f"\n[{citations[i]} | match {scores[i]:.2f}]")
            print(passages[i])