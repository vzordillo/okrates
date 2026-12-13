project = "okrates"
author = "Viejay Ordillo"
copyright = "Viejay Ordillo"

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx_design",
    "sphinx_copybutton",
    "sphinxcontrib.mermaid",
    "sphinxcontrib.bibtex",
]
# Bibliography: refs.bib; every entry checked against its Crossref record.
bibtex_bibfiles = ["refs.bib"]
bibtex_reference_style = "author_year"
bibtex_default_style = "plain"
math_numfig = True
numfig = True
math_eqref_format = "({number})"
myst_enable_extensions = ["colon_fence", "dollarmath", "amsmath", "linkify"]
nb_execution_mode = "force"
nb_execution_raise_on_error = True
autodoc_typehints = "signature"
templates_path = ["_templates"]
html_js_files = [("selection.js", {"defer": "defer"}), ("a11y.js", {"defer": "defer"})]

exclude_patterns = ["_build", ".venv", "requirements.txt", "build.sh"]
html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_title = "okrates"
html_theme_options = {
    "navigation_with_keys": False,
    "navbar_center": [],
    "show_toc_level": 2,
    "secondary_sidebar_items": ["page-toc"],
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/vzordillo/okrates",
            "icon": "fa-brands fa-github",
        }
    ],
}
html_sidebars = {"**": ["chapters.html"]}

# Mermaid is vendored, not loaded from a CDN. Source: mermaid 11.12.1,
# https://cdn.jsdelivr.net/npm/mermaid@11.12.1/dist/mermaid.esm.min.mjs and every
# chunk it imports (74 files under _static/mermaid/, fetched once).
# SHA-256 of mermaid.esm.min.mjs:
#   0075d22b58e8bb013848f1fa2ab0da72c9af9ad1d0be11989d3fbb87047384c8
# SHA-256 of `find . -type f ! -name LICENSE | LC_ALL=C sort | xargs sha256sum` run in _static/mermaid/:
#   0edb6435ea37aa38a134dd2e2989c5f50a14f2961f12a37c5f0f379f893e39d5
# Mermaid is MIT-licensed; its notice is _static/mermaid/LICENSE, from
# https://cdn.jsdelivr.net/npm/mermaid@11.12.1/LICENSE (SHA-256
# ec9fb67dcb25eccc416ed56e1aab819222c805a2a4bfe4cb19e7556bf2ffde80).
mermaid_use_local = "mermaid/mermaid.esm.min.mjs"

# MathJax is vendored, not loaded from a CDN. Sources (fetched once from jsDelivr):
#   https://cdn.jsdelivr.net/npm/mathjax@4.1.3/tex-mml-chtml.js
#   https://cdn.jsdelivr.net/npm/@mathjax/mathjax-newcm-font@4.1.3/chtml/woff2/*.woff2 (105 files)
#   https://cdn.jsdelivr.net/npm/@mathjax/mathjax-newcm-font@4.1.3/chtml/dynamic/*.js (40 files)
#   https://cdn.jsdelivr.net/npm/mathjax@4.1.3/sre/speech-worker.js and sre/mathmaps/{base,en}.json
#   (speech and Braille worker; English only)
#   https://cdn.jsdelivr.net/npm/mathjax@4.1.3/a11y/assistive-mml.js (hidden MathML copy of each
#   equation for screen readers; not in the combined bundle; fetched 2026-12-13, SHA-256
#   9c1166c7c2ca2e57d5d25cc3bf71dc5369d32b9a4260151f998c0bed77d55dc3)
# (mathjax@4 resolved to 4.1.3 on 2026-12-13.) tex-mml-chtml.js bundles the TeX input
# (including amsmath) and the CHTML output; the font files are loaded on demand.
# SHA-256 of `find . -type f ! -name LICENSE ! -name NOTICE | LC_ALL=C sort | xargs sha256sum | sha256sum`
# run in _static/mathjax/:
#   33ca95b58632be9b440d0932d2310f1f3415a6081a5e92ff480b9696921d98c6 (150 hashed files, including a11y/assistive-mml.js)
# MathJax is Apache-2.0; its notice is _static/mathjax/LICENSE, from
# https://cdn.jsdelivr.net/npm/mathjax@4.1.3/LICENSE. The font package declares
# Apache-2.0 (package.json) but ships no LICENSE or NOTICE file; _static/mathjax/fonts/LICENSE
# is the standard Apache-2.0 text (copied from the MathJax package) covering it. The MathJax
# package ships no NOTICE.
# mathjax-config.js points the loader and font URLs at _static/mathjax relative to
# each page (data-content_root); it overrides the CDN defaults inside the component.
mathjax_path = "mathjax/tex-mml-chtml.js"
mathjax_config_path = "mathjax-config.js"
