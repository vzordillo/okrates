// Icons inside labelled buttons are decorative; hide them from assistive technology.
// sphinx-copybutton inserts its button and SVG after load, so this runs on DOMContentLoaded
// and again once the page has loaded.
function okHideIcons() {
  for (const svg of document.querySelectorAll("button svg, a.headerlink svg")) {
    svg.setAttribute("aria-hidden", "true");
    svg.setAttribute("focusable", "false");
  }
}
document.addEventListener("DOMContentLoaded", okHideIcons);
window.addEventListener("load", okHideIcons);
