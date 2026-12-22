"use strict";

// Apply the saved palette before the stylesheet paints the first frame.
function applyTheme(value) {
  const theme = value === "dark" ? "dark" : "light";
  document.documentElement.dataset.theme = theme;
  document.querySelector('meta[name="theme-color"]').content = theme === "dark" ? "#101722" : "#f3f5f8";
  const picker = document.querySelector("#theme-choice");
  if (picker) picker.value = theme;
  const toggle = document.querySelector("#theme-toggle");
  if (toggle) {
    const label = theme === "dark" ? toggle.dataset.light : toggle.dataset.dark;
    toggle.title = label;
    toggle.setAttribute("aria-label", label);
  }
}

function chooseTheme(theme) {
  applyTheme(theme);
  try { localStorage.setItem("p04.theme", theme); } catch { /* Session-only in restricted browsers. */ }
}

const systemTheme = window.matchMedia("(prefers-color-scheme: dark)");
function syncTheme() {
  let saved;
  try { saved = localStorage.getItem("p04.theme") || localStorage.getItem("p04_theme"); } catch {}
  applyTheme(saved || (systemTheme.matches ? "dark" : "light"));
}
syncTheme();
systemTheme.addEventListener?.("change", syncTheme);
window.addEventListener("storage", event => {
  if (["p04.theme", "p04_theme", null].includes(event.key)) syncTheme();
});
document.addEventListener("click", event => {
  if (event.target.closest("#theme-toggle")) {
    chooseTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
  }
});
document.addEventListener("change", event => {
  if (event.target.id === "theme-choice") chooseTheme(event.target.value);
});
