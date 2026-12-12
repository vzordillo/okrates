// MathJax 4 is vendored under _static/mathjax/ (see conf.py). Paths are resolved
// against the page's content root so that pages in subfolders find the files.
// dynamicPrefix is resolved against the mathjax path, fontURL against the page.
// MyST has already set window.MathJax.options; add to it, do not replace it.
(function () {
  var root = document.documentElement.getAttribute("data-content_root") || "./";
  var mj = window.MathJax || {};
  mj.loader = {
    paths: { mathjax: root + "_static/mathjax", fonts: root + "_static/mathjax/fonts" },
    versionWarnings: false,
  };
  mj.chtml = {
    fontURL: root + "_static/mathjax/fonts/chtml/woff2",
    dynamicPrefix: "fonts/chtml/dynamic",
  };
  window.MathJax = mj;
})();
