/* Typeset the math that pymdownx.arithmatex marked up, on every navigation. */
window.document$.subscribe(({ body }) => {
  if (!window.katex) return; // blocked or offline: the TeX source stays readable
  for (const element of body.querySelectorAll(".arithmatex")) {
    const display = element.tagName === "DIV";
    window.katex.render(element.textContent.trim().slice(2, -2), element, {
      displayMode: display,
      throwOnError: false,
    });
  }
});
