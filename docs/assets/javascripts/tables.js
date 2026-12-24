/* A table too wide for the screen scrolls, so let the keyboard reach it. */
window.document$.subscribe(() => {
  const reachable = new ResizeObserver((entries) => {
    for (const { target } of entries) {
      if (target.scrollWidth > target.clientWidth) target.tabIndex = 0;
      else target.removeAttribute("tabindex");
    }
  });
  /* The theme wraps each table once it has rendered the page. */
  requestAnimationFrame(() => {
    for (const wrapper of document.querySelectorAll(".md-typeset__scrollwrap")) {
      reachable.observe(wrapper);
    }
  });
});
