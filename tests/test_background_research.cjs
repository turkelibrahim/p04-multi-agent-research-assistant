const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "..", "web", "app.js"), "utf8");
const start = source.indexOf("async function startResearch(draft)");
const end = source.indexOf('document.addEventListener("submit", event => {', start);

function setup() {
  const main = {innerHTML: "", focus() {}, querySelector() { return null; }};
  const sidebar = {innerHTML: "", setAttribute() {}};
  const background = {innerHTML: ""};
  const location = {hash: "#/"};
  const pending = [];
  const reader = {
    read() { return new Promise(resolve => pending.push(resolve)); },
    cancel() { return Promise.resolve(); },
  };
  const document = {
    title: "", activeElement: null, documentElement: {lang: "tr"},
    querySelector(selector) {
      return {"#workspace": main, "#sidebar": sidebar, "#background-research": background}[selector] || null;
    },
    querySelectorAll() { return []; }, addEventListener() {},
  };
  const context = vm.createContext({
    document, location, history: {pushState(_state, _title, url) { location.hash = url; }},
    fetch: async url => url === "/api/research/stream"
      ? {ok: true, body: {pipeThrough() { return {getReader() { return reader; }}; }}}
      : {ok: true, json: async () => ({runs: []})},
    TextDecoderStream, URLSearchParams, Intl, Date, console,
    setInterval() { return 1; }, clearInterval() {}, setTimeout,
  });
  vm.runInContext(source.slice(0, end), context);
  const state = vm.runInContext("state", context);
  const emit = async event => {
    while (!pending.length) await new Promise(resolve => setImmediate(resolve));
    pending.shift()({done: false, value: `data: ${JSON.stringify(event)}\n\n`});
    await new Promise(resolve => setImmediate(resolve));
  };
  return {context, main, background, location, state, emit};
}

test("switching pages before the started event preserves the selected page", async () => {
  const app = setup();
  const work = vm.runInContext('startResearch({question:"A sufficiently long research question"})', app.context);
  app.location.hash = "#/documents";
  app.state.revision++;
  app.main.innerHTML = "documents page";
  await app.emit({type: "started", run_id: "run_example"});
  await app.emit({type: "event", node_name: "planner", status: "start", message: "Planning"});
  assert.equal(app.location.hash, "#/documents");
  assert.equal(app.main.innerHTML, "documents page");
  assert.match(app.background.innerHTML, /run_example/);
  await app.emit({type: "complete", data: {metadata: {run_id: "run_example"}}});
  await work;
  assert.equal(app.main.innerHTML, "documents page");
  assert.match(app.background.innerHTML, /Araştırma tamamlandı/);
});

test("switching pages after the started event keeps the stream in the background", async () => {
  const app = setup();
  const work = vm.runInContext('startResearch({question:"A sufficiently long research question"})', app.context);
  await app.emit({type: "started", run_id: "run_example"});
  assert.equal(app.location.hash, "#/run/run_example");
  app.location.hash = "#/papers";
  app.state.revision++;
  app.main.innerHTML = "academic search page";
  await app.emit({type: "event", node_name: "researcher", status: "start", message: "Searching"});
  assert.equal(app.main.innerHTML, "academic search page");
  await app.emit({type: "complete", data: {metadata: {run_id: "run_example"}}});
  await work;
  assert.equal(app.main.innerHTML, "academic search page");
  assert.match(app.background.innerHTML, /Araştırma tamamlandı/);
});

test("returning to a running research shows its result on completion", async () => {
  const app = setup();
  vm.runInContext('showRun = (_bundle, tab) => { main.innerHTML = "result: " + tab; }', app.context);
  const work = vm.runInContext('startResearch({question:"A sufficiently long research question"})', app.context);
  await app.emit({type: "started", run_id: "run_example"});
  app.location.hash = "#/documents";
  app.state.revision++;
  app.location.hash = "#/run/run_example/sources";
  app.state.revision++;
  await app.emit({type: "event", node_name: "researcher", status: "start", message: "Searching"});
  assert.match(app.main.innerHTML, /Araştırılıyor/);
  await app.emit({type: "complete", data: {metadata: {run_id: "run_example"}}});
  await work;
  assert.equal(app.main.innerHTML, "result: sources");
});
