import pymupdf
from pathlib import Path
p = Path('./imgs')
p.mkdir(parents=True, exist_ok=True)

pdfs = Path('./pdfs/')
for path in pdfs.glob("*.pdf"):
    doc = pymupdf.open(path)
    title = path.stem
    for i, page in enumerate(doc):
        pix = page.get_pixmap(dpi=450)
        pix.save(p / f'{title}-{i+1}.png')

