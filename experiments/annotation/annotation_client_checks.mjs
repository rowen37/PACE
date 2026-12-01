// Execute only the submission function with a fake DOM/network, never a live POST.
import fs from "node:fs";
import vm from "node:vm";
import assert from "node:assert/strict";

const html = fs.readFileSync(new URL("./streetview_annotation.html", import.meta.url), "utf8");
const source = html.match(/async function answer\(input\) \{[\s\S]*?\n\}/)[0];
function context(fetch) {
  const buttons = [{disabled: false}, {disabled: false}];
  const c = {
    shown: {t: {kind: "rating", question_id: "r1"}}, index: 0,
    submitting: false, answeredIds: new Set(), activeMs: 0, lastActive: null,
    annotator: () => "001", document: {querySelectorAll: () => buttons},
    performance: {now: () => 0}, renders: 0, alerts: [], fetch,
    alert: text => c.alerts.push(text), render: () => c.renders++, buttons,
  };
  vm.createContext(c); vm.runInContext(source, c);
  return c;
}
for (const fetch of [
  async () => ({ok: false, status: 500}),
  async () => ({ok: false, status: 409}),
  async () => ({ok: true, json: async () => ({saved: "wrong"})}),
  async () => ({ok: true, json: async () => {throw new Error("invalid JSON");}}),
  async () => {throw new Error("network failure");},
]) {
  const c = context(fetch);
  await c.answer("A");
  assert.equal(c.index, 0); assert.equal(c.renders, 0);
  assert.equal(c.shown.t.question_id, "r1"); assert.equal(c.submitting, false);
  assert.equal(c.answeredIds.size, 0); assert.equal(c.alerts.length, 1);
  assert(c.buttons.every(b => !b.disabled));
}
let resolve, calls = 0;
const pending = new Promise(r => {resolve = r;});
const c = context(async () => {calls++; await pending; return {ok: true, json: async () => ({saved: "r1"})};});
const first = c.answer("A");
await c.answer("B");
assert.equal(calls, 1); assert.equal(c.index, 0);
resolve(); await first;
assert.equal(c.index, 1); assert.equal(c.renders, 1);
assert(c.answeredIds.has("r1")); assert.equal(c.submitting, false);
const renderSource = html.match(/function render\(\) \{[\s\S]*?\n\}/)[0];
const elements = {};
const r = {
  index: 0, queue: ["done1", "new", "done2"].map(question_id => ({question_id, kind: "rating", images: [], options: []})),
  answeredIds: new Set(["done1", "done2"]), shown: null,
  document: {hidden: false, getElementById: id => elements[id] ??= {firstElementChild: {style: {}}}},
  img: () => "", optionButtons: () => "", performance: {now: () => 0}, activeMs: 0, lastActive: null,
};
vm.createContext(r); vm.runInContext(renderSource, r); r.render();
assert.equal(r.index, 1); assert.equal(r.shown.t.question_id, "new");
r.answeredIds.add("new"); r.index++; r.render();
assert.equal(r.index, 3); assert.equal(r.shown, null);
console.log("PASS: HTTP/network/receipt failures keep question; concurrent submits blocked; success acknowledged; saved questions skipped");
