"""Check local links in book articles and the rendered public Python API."""

from pathlib import Path
from urllib.parse import unquote, urlsplit

from bs4 import BeautifulSoup

import okrates

root = Path(__file__).parent / "_build" / "html"
errors = []
pages = {}
for source in root.rglob("*.html"):
    if source.relative_to(root).parts[0] in {"rust", "_static"}:
        continue
    page = BeautifulSoup(source.read_text(encoding="utf-8"), "html.parser")
    pages[source.resolve()] = page

SITE_NETLOC = "vzordillo.github.io"
SITE_PREFIX = "/okrates"

for source, page in pages.items():
    for link in page.select("article a[href], article img[src]"):
        url = urlsplit(link.get("href", link.get("src")))
        if url.scheme or url.netloc:
            if (
                url.scheme in {"http", "https"}
                and url.netloc == SITE_NETLOC
                and (url.path == SITE_PREFIX or url.path.startswith(f"{SITE_PREFIX}/"))
            ):
                rel = unquote(url.path).removeprefix(SITE_PREFIX).lstrip("/")
                target = (root / rel).resolve() if rel else (root / "index.html").resolve()
                if url.path.endswith("/") or target.is_dir():
                    target = (target / "index.html").resolve()
            else:
                continue
        else:
            target = (source.parent / unquote(url.path)).resolve() if url.path else source
        if not target.is_file():
            errors.append(f"{source}: missing {target}")
        elif url.fragment and target in pages and not pages[target].find(id=unquote(url.fragment)):
            errors.append(f"{source}: missing {target}#{url.fragment}")

api = pages[(root / "reference/python.html").resolve()]
for name in okrates.__all__:
    if not api.find(id=f"okrates.{name}"):
        errors.append(f"missing Python API entry for {name}")
if errors:
    raise SystemExit("\n".join(errors))
print(f"Checked {len(pages)} pages and {len(okrates.__all__)} Python exports.")
