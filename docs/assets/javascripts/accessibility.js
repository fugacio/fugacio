/* Fixes for the elements that the theme adds once it has rendered the page. */
window.document$.subscribe(() => {
  /* A table too wide for the screen scrolls, so let the keyboard reach it. */
  const reachable = new ResizeObserver((entries) => {
    for (const { target } of entries) {
      if (target.scrollWidth > target.clientWidth) target.tabIndex = 0;
      else target.removeAttribute("tabindex");
    }
  });
  requestAnimationFrame(() => {
    for (const wrapper of document.querySelectorAll(".md-typeset__scrollwrap")) {
      reachable.observe(wrapper);
    }
    /* Each copy button sits in a <nav>, which would fill the list of landmarks. */
    for (const nav of document.querySelectorAll(".md-code__nav")) nav.role = "none";
  });
});
