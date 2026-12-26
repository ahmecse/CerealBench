/* CerealBench project page: copy the BibTeX citation. */
(function () {
  "use strict";

  const copyBtn = document.getElementById("copy-bib");
  const bib = document.getElementById("bibtex");
  if (!copyBtn || !bib) return;

  const originalLabel = copyBtn.textContent;
  const originalAriaLabel = copyBtn.getAttribute("aria-label");
  let resetTimer;

  function citationText() {
    const code = bib.querySelector("code") || bib;
    return code.textContent.replace(/\r\n?/g, "\n").trim();
  }

  async function writeClipboard(text) {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return;
    }

    const helper = document.createElement("textarea");
    helper.value = text;
    helper.setAttribute("readonly", "");
    helper.setAttribute("aria-hidden", "true");
    helper.style.position = "fixed";
    helper.style.top = "-9999px";
    helper.style.opacity = "0";
    document.body.appendChild(helper);
    helper.focus();
    helper.select();
    helper.setSelectionRange(0, helper.value.length);
    let copied = false;
    try {
      copied = document.execCommand("copy");
    } finally {
      helper.remove();
    }
    if (!copied) throw new Error("Clipboard copy failed");
  }

  function restoreLabel() {
    copyBtn.textContent = originalLabel;
    if (originalAriaLabel) copyBtn.setAttribute("aria-label", originalAriaLabel);
    copyBtn.classList.remove("is-copied");
  }

  copyBtn.addEventListener("click", async function () {
    window.clearTimeout(resetTimer);
    try {
      await writeClipboard(citationText());
      copyBtn.textContent = "Copied";
      copyBtn.setAttribute("aria-label", "BibTeX citation copied");
      copyBtn.classList.add("is-copied");
    } catch (err) {
      copyBtn.textContent = "Select and copy";
      copyBtn.classList.remove("is-copied");
      const range = document.createRange();
      range.selectNodeContents(bib);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
    }
    resetTimer = window.setTimeout(restoreLabel, 2000);
  });
})();
