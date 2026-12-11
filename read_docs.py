import glob, io, sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
from docx import Document

out = io.StringIO()
for path in glob.glob("*.docx"):
    out.write("=" * 80 + "\n")
    out.write("FILE: " + path + "\n")
    out.write("=" * 80 + "\n")
    doc = Document(path)
    for p in doc.paragraphs:
        text = p.text.strip()
        if text:
            out.write(f"[{p.style.name}] {text}\n")
    for ti, table in enumerate(doc.tables):
        out.write(f"--- TABLE {ti+1} ---\n")
        for row in table.rows:
            out.write(" | ".join(c.text.strip().replace("\n", " ") for c in row.cells) + "\n")
    out.write("\n")

with open("docs_text.txt", "w", encoding="utf-8") as f:
    f.write(out.getvalue())
print("written")
