"""Generate inline SVGs using the documentation theme."""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

SVG = "http://www.w3.org/2000/svg"
XLINK = "http://www.w3.org/1999/xlink"
ET.register_namespace("", SVG)
ET.register_namespace("xlink", XLINK)
TITLE = f"{{{SVG}}}title"
NAMES = ("fecr-ris-onsager", "fecr-ris-segregation", "reaction-network-mm", "catalog-scaling",
         "ionic-diffusion-fcc", "surface-catalysis-co")
COORDS = "d points x y x1 y1 x2 y2 cx cy r rx ry width height transform viewBox".split()
COLORS = {
    "#d95926": "var(--ok-d2)",
    "#2a78d6": "var(--ok-d1)",
    "#1f8c6d": "var(--ok-d3)",
    "#787880": "var(--ok-muted)",
    "black": "var(--ok-ink)",
    "#000": "var(--ok-ink)",
    "#000000": "var(--ok-ink)",
}
TEXT_TAGS = {f"{{{SVG}}}text", f"{{{SVG}}}tspan"}
TEXT_COLORS = {
    **COLORS,
    "#d95926": "var(--ok-d2-text)",
    "#1f8c6d": "var(--ok-d3-text)",
}


def themed(key, value, is_text=False):
    if key == "font-family":
        return "var(--ok-sans)"
    if key in ("fill", "stroke"):
        color = value.strip().lower()
        palette = TEXT_COLORS if (is_text and key == "fill") else COLORS
        if color in palette:
            return palette[color]
        if color not in ("none", "white", "#fff", "#ffffff", "currentcolor") and not color.startswith("url(#"):
            raise ValueError(f"ESCALATE: unexpected {key} color {value}")
    return value


def restyle(element, prefix):
    is_text = element.tag in TEXT_TAGS
    for key, value in element.items():
        if key == "id":
            value = prefix + value
        elif key in ("href", f"{{{XLINK}}}href") and value.startswith("#"):
            value = "#" + prefix + value[1:]
        element.set(key, value.replace("url(#", "url(#" + prefix))

    style = {}
    for key in ("fill", "stroke", "font-family"):
        if key in element.attrib:
            value = element.get(key)
            replacement = themed(key, value, is_text=is_text)
            if replacement != value or key == "font-family":
                style[key] = replacement
                del element.attrib[key]
    for declaration in element.get("style", "").split(";"):
        if declaration.strip():
            key, value = declaration.split(":", 1)
            style[key.strip()] = themed(key.strip(), value.strip(), is_text=is_text)
    if style:
        element.set("style", "; ".join(f"{k}: {v}" for k, v in style.items()))


def check_coordinates(source, output):
    before = ET.parse(source).getroot()
    after = ET.parse(output).getroot()
    if before.find(TITLE) is None:
        before.insert(0, ET.Element(TITLE))
    for count, (a, b) in enumerate(zip(before.iter(), after.iter(), strict=True), 1):
        if a.tag != b.tag:
            raise ValueError(f"{source}: element {count} changed tag")
        for key in COORDS:
            if a is before and key in ("width", "height"):
                continue
            if a.get(key) != b.get(key):
                raise ValueError(f"{source}: element {count} changed {key}")
    return count


def generate(source, output):
    root = ET.parse(source).getroot()
    if not root.get("viewBox"):
        raise ValueError(f"ESCALATE: {source} lacks viewBox")
    root.set("width", "100%")
    root.attrib.pop("height", None)
    if root.find(TITLE) is None:
        title = ET.Element(TITLE)
        title.text = source.stem.replace("-", " ").capitalize()
        root.insert(0, title)
        root.set("role", "img")
    for element in root.iter():
        restyle(element, source.stem + "-")
    ET.ElementTree(root).write(output, encoding="utf-8", xml_declaration=False)
    count = check_coordinates(source, output)
    print(f"{source.stem}: {count} elements, coordinates identical")


if __name__ == "__main__":
    src, dest = map(Path, sys.argv[1:])
    dest.mkdir(parents=True, exist_ok=True)
    for name in NAMES:
        generate(src / f"{name}.svg", dest / f"{name}.svg")
