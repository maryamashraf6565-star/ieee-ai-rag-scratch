"""Split ieee_handbook.md into chunks, one per '## ' section,
breaking any section longer than MAX_CHARS into smaller pieces."""

from pathlib import Path

MAX_CHARS = 1000  # largest chunk size, in characters

# Resolve the handbook relative to this file (src/ -> project root -> docs/),
# so the script works no matter which folder it is run from
HANDBOOK_PATH = Path(__file__).resolve().parent.parent / "docs" / "ieee_handbook.md"

with open(HANDBOOK_PATH, encoding="utf-8") as f:
    lines = f.read().splitlines(keepends=True)

# Pass 1: group lines into sections, starting a new one at each '## ' heading
sections = []
current = []
for line in lines:
    if line.startswith("## ") and current:
        sections.append("".join(current))
        current = []
    current.append(line)
if current:
    sections.append("".join(current))

# Pass 2: split oversized sections on line boundaries,
# repeating the section heading at the top of every continuation piece
def chunking():
    chunks = []  # fresh list on every call, so repeated calls don't duplicate chunks
    for section in sections:
        first_line = section.splitlines(keepends=True)[0]
        heading = first_line if first_line.startswith("## ") else ""
        piece = ""
        for line in section.splitlines(keepends=True):
            if piece.strip() and piece != heading and len(piece) + len(line) > MAX_CHARS:
                chunks.append(piece)
                piece = heading  # carry the heading into the next piece
            piece += line
        if piece.strip() and piece != heading:
            chunks.append(piece)
    
    return chunks
#for debuging
if __name__ == "__main__":  # runs only with: python chunk_handbook.py
    for i, chunk in enumerate(chunking(), start=1):
        title = chunk.strip().splitlines()[0]
        print(f"Chunk {i:02d} | {len(chunk):4d} chars | {title}")
