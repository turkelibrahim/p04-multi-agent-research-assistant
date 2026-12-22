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

try { applyTheme(localStorage.getItem("p04.theme")); } catch { applyTheme("light"); }
window.addEventListener("storage", event => {
  if (event.key === "p04.theme" || event.key === null) applyTheme(event.newValue);
});
document.addEventListener("click", event => {
  if (event.target.closest("#theme-toggle")) {
    chooseTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
  }
});
document.addEventListener("change", event => {
  if (event.target.id === "theme-choice") chooseTheme(event.target.value);
});
