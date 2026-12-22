const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "..", "web", "app.js"), "utf8");

function setup(count) {
  const list = {innerHTML: ""};
  const pagination = {innerHTML: ""};
  const sidebar = {innerHTML: "", setAttribute() {}};
  const listeners = {};
  const context = vm.createContext({
    document: {querySelector(selector) {
      return {"#workspace": {}, "#sidebar": sidebar, "#history-list": list, "#history-pagination": pagination}[selector] || null;
    }, addEventListener(type, callback) { (listeners[type] ||= []).push(callback); },
    documentElement: {dataset: {theme: "light"}}},
    location: {hash: "#/"}, Intl, Date,
  });
  vm.runInContext(source.slice(0, source.indexOf("async function startResearch(draft)")), context);
  const state = vm.runInContext("state", context);
  state.runs = Array.from({length: count}, (_, i) => ({
    run_id: `run_${i + 1}`, display_title: `Research ${i + 1}`, question: `Question ${i + 1}`,
    started_at: "2026-12-22T12:00:00Z", mode: "live", supported_claim_count: i + 1, quality_score: 80,
  }));
  const render = () => vm.runInContext("renderHistory()", context);
  const links = () => [...list.innerHTML.matchAll(/href="#\/run\/run_(\d+)"/g)].map(match => Number(match[1]));
  return {context, state, list, pagination, sidebar, listeners, render, links};
}

test("merged sidebar keeps theme and connections controls beside history pages", () => {
  const app = setup(12);
  vm.runInContext("renderSidebar()", app.context);
  assert.match(app.sidebar.innerHTML, /data-toggle-theme/);
  assert.match(app.sidebar.innerHTML, /data-toggle-connections/);
  assert.match(app.sidebar.innerHTML, /id="history-pagination"/);
  assert.deepEqual(app.links(), [1, 2, 3, 4, 5]);
});

test("history shows five research records per page with numbered controls", () => {
  const app = setup(12);
  app.render();
  assert.deepEqual(app.links(), [1, 2, 3, 4, 5]);
  assert.match(app.pagination.innerHTML, /data-history-page="2"/);
  assert.match(app.pagination.innerHTML, /data-history-page="3"/);
  for (const callback of app.listeners.click) callback({target: {closest(selector) {
    return selector === "[data-history-page]" ? {dataset: {historyPage: "2"}, disabled: false} : null;
  }}});
  assert.deepEqual(app.links(), [6, 7, 8, 9, 10]);
  assert.match(app.pagination.innerHTML, /aria-current="page">2<\/button>/);
  app.state.historyPage = 3;
  app.render();
  assert.deepEqual(app.links(), [11, 12]);
});

test("history clamps an invalid page after filtering or deletion", () => {
  const app = setup(12);
  app.state.historyPage = 3;
  app.state.filter = "Research 1";
  app.render();
  assert.equal(app.state.historyPage, 1);
  assert.deepEqual(app.links(), [1, 10, 11, 12]);
  assert.equal(app.pagination.innerHTML, "");
  app.state.runs = [];
  app.render();
  assert.match(app.list.innerHTML, /Araştırma bulunamadı/);
  assert.equal(app.pagination.innerHTML, "");
});

test("typing in the history filter returns to the first page", () => {
  const app = setup(12);
  app.state.historyPage = 2;
  app.render();
  for (const callback of app.listeners.input) callback({target: {id: "history-search", value: "Research 1"}});
  assert.equal(app.state.historyPage, 1);
  assert.deepEqual(app.links(), [1, 10, 11, 12]);
});

test("many history pages keep the number controls compact", () => {
  const app = setup(100);
  app.state.historyPage = 10;
  app.render();
  const numbers = [...app.pagination.innerHTML.matchAll(/aria-label="(\d+)"/g)].map(match => Number(match[1]));
  assert.deepEqual(numbers, [8, 9, 10, 11, 12]);
  assert.deepEqual(app.links(), [46, 47, 48, 49, 50]);
});
