// Tests for web/assets/logic.js (run by tests/test_web.py, or directly: node --test tests/web/logic.test.mjs).
// logic.js is loaded as a data: URL so it is always treated as an ES module, whatever the Node version.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";

const source = readFileSync(new URL("../../web/assets/logic.js", import.meta.url), "utf8");
const logic = await import("data:text/javascript;charset=utf-8," + encodeURIComponent(source));

test("Retry-After: seconds, HTTP dates, junk", () => {
  assert.equal(logic.parseRetryAfter("58"), 58);
  assert.equal(logic.parseRetryAfter("0"), 1);                       // never "try again in 0 s"
  assert.equal(logic.parseRetryAfter(null), null);
  assert.equal(logic.parseRetryAfter(""), null);
  assert.equal(logic.parseRetryAfter("soon"), null);
  const now = Date.parse("2026-12-07T10:00:00Z");
  assert.equal(logic.parseRetryAfter("Mon, 07 Dec 2026 10:00:30 GMT", now), 30);
});

test("429 and 503 block the button for Retry-After seconds and say so", () => {
  const limited = logic.describeError({status: 429, retryAfter: "42"});
  assert.equal(limited.waitSeconds, 42);
  assert.match(limited.text, /42 s\./);
  const busy = logic.describeError({status: 503, retryAfter: "2"});
  assert.equal(busy.waitSeconds, 2);
  assert.match(busy.title, /busy/);
  assert.equal(logic.describeError({status: 429}).waitSeconds, 60);   // header missing: a safe default
});

test("every other failure has a clear message and doesn't block", () => {
  const cases = [
    [{status: 504}, /too long/], [{status: 413}, /too long/], [{status: 502}, /restarting/],
    [{status: 500}, /went wrong/], [{network: true}, /reach the server/], [{timeout: true}, /too long/],
    [{status: 422, detail: "the message is longer than 2000 characters"}, /can't be checked/],
    [{status: 422, detail: [{loc: ["body", "text"], msg: "too short"}]}, /can't be checked/],
  ];
  for (const [failure, title] of cases) {
    const info = logic.describeError(failure);
    assert.match(info.title, title, JSON.stringify(failure));
    assert.equal(info.waitSeconds, 0);
    assert.ok(info.text.length > 10);
  }
  assert.match(logic.describeError({status: 422, detail: "the message is longer than 2000 characters"}).text,
               /2000 characters/);
});

test("verdicts and claim labels in plain language, unknown values handled", () => {
  for (const verdict of ["TRUE", "FALSE", "PARTLY VERIFIED", "UNVERIFIED"]) {
    const v = logic.describeVerdict(verdict);
    assert.ok(v.en && v.hi && v.tone, verdict);
    assert.notEqual(v.en, verdict);
  }
  assert.equal(logic.describeLabel("REFUTES").tone, "false");
  assert.equal(logic.describeLabel("NOT ENOUGH INFO").en, "Not enough evidence");
  assert.equal(logic.describeVerdict("SOMETHING NEW").tone, "unverified");
});

test("only http(s) links survive", () => {
  assert.equal(logic.safeUrl("https://hi.wikipedia.org/wiki/राँची"), "https://hi.wikipedia.org/wiki/%E0%A4%B0%E0%A4%BE%E0%A4%81%E0%A4%9A%E0%A5%80");
  assert.equal(logic.safeUrl("javascript:alert(1)"), null);
  assert.equal(logic.safeUrl("data:text/html,x"), null);
  assert.equal(logic.safeUrl("not a url"), null);
  assert.equal(logic.safeUrl(null), null);
});

test("licence line: Wikipedia is attributed with a link to CC BY-SA", () => {
  const wiki = logic.licenceOf({source: "wikipedia", licence: "CC BY-SA 4.0"});
  assert.match(wiki.text, /Wikipedia, CC BY-SA 4\.0/);
  assert.equal(wiki.url, "https://creativecommons.org/licenses/by-sa/4.0/");
  assert.equal(logic.licenceOf({source: "demo"}).url, null);
  assert.match(logic.licenceOf({source: "other", licence: "X"}).text, /X/);
});

test("character count matches the server (code points) and scores are rounded", () => {
  assert.equal(logic.charCount("रांची"), 5);
  assert.equal(logic.charCount("a😀b"), 3);                       // an emoji is one code point, two UTF-16 units
  assert.equal(logic.formatScore(0.98765), "0.99");
  assert.equal(logic.formatScore(undefined), "–");
});

test("feedback body: only the API's fields, empty ones left out", () => {
  assert.deepEqual(logic.feedbackBody("id", "up", "", "  "), {check_id: "id", rating: "up"});
  assert.deepEqual(logic.feedbackBody("id", "down", "outdated", " old news "),
                   {check_id: "id", rating: "down", reason: "outdated", comment: "old news"});
  assert.deepEqual(Object.keys(logic.feedbackBody("id", "up", null, null)), ["check_id", "rating"]);
});

test("feedback errors say whether anything was stored", () => {
  assert.match(logic.describeFeedbackError({status: 404}), /24 hours/);
  assert.match(logic.describeFeedbackError({status: 503}), /nothing was stored/);
  assert.match(logic.describeFeedbackError({status: 429, retryAfter: "30"}), /30 s\./);
  assert.match(logic.describeFeedbackError({network: true}), /couldn't be sent/);
  assert.match(logic.describeFeedbackError({status: 500}), /not saved/);
});

test("six reasons, each with wording", () => {
  assert.equal(logic.FEEDBACK_REASONS.length, 6);
  for (const [code, label] of logic.FEEDBACK_REASONS) assert.ok(code && label);
});
