// VeriFact page: form → POST /verify (same origin, anonymous: no API key) → result card.
// Text from the server (claims, evidence) is only ever set with textContent, never as HTML.
import {
  CLIENT_TIMEOUT_MS, MAX_CHARS, charCount, describeError, describeLabel, describeVerdict, formatScore, licenceOf,
  safeUrl,
} from "./logic.js";

const $ = (id) => document.getElementById(id);
const form = $("check-form");
const input = $("message");
const button = $("check");
const counter = $("counter");
let busy = false;
let blockedUntil = 0;     // after a 429/503: the button stays off until then (ms timestamp)
let countdown = null;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

function show(id, visible) {
  $(id).hidden = !visible;
}

function updateCounter() {
  const count = charCount(input.value);
  counter.textContent = `${count} / ${MAX_CHARS}`;
  counter.classList.toggle("over", count > MAX_CHARS);
  updateButton();
}

function updateButton() {
  const waiting = Date.now() < blockedUntil;
  const count = charCount(input.value.trim());
  button.disabled = busy || waiting || count === 0 || count > MAX_CHARS;
}

function showError(info) {
  $("error-title").textContent = info.title;
  $("error-text").textContent = info.text;
  show("error", true);
  $("error").scrollIntoView({behavior: "smooth", block: "nearest"});   // on a phone it's below the fold
  if (info.waitSeconds > 0) {
    blockedUntil = Date.now() + info.waitSeconds * 1000;
    clearInterval(countdown);
    countdown = setInterval(() => {
      const left = Math.ceil((blockedUntil - Date.now()) / 1000);
      if (left <= 0) {
        clearInterval(countdown);
        $("error-text").textContent = "You can try again now.";
      } else {
        $("error-text").textContent = info.text.replace(/\d+ s\./, `${left} s.`);
      }
      updateButton();
    }, 1000);
  }
  updateButton();
}

function renderEvidence(list, evidence) {
  for (const item of evidence) {
    const li = el("li", "passage");
    const head = el("p", "passage-title");
    const url = safeUrl(item.url);
    if (url) {
      const link = el("a", null, item.title || item.passage_id);
      link.href = url;
      link.rel = "noopener noreferrer";
      link.target = "_blank";
      head.append(link);
    } else {
      head.textContent = item.title || item.passage_id;
    }
    li.append(head);
    const text = el("p", "passage-text", item.text);
    text.dir = "auto";
    if (item.language) text.lang = item.language === "hi-Latn" ? "hi-Latn" : item.language;
    li.append(text);
    const licence = licenceOf(item);
    const line = el("p", "licence");
    if (licence.url) {
      const link = el("a", null, licence.text);
      link.href = licence.url;
      link.rel = "noopener noreferrer";
      link.target = "_blank";
      line.append(link);
    } else {
      line.textContent = licence.text;
    }
    li.append(line);
    list.append(li);
  }
}

function renderScores(dl, claim) {
  const add = (term, value) => {
    dl.append(el("dt", null, term), el("dd", null, value));
  };
  add("Claim score", formatScore(claim.confidence));
  for (const item of claim.evidence) {
    const probs = item.probabilities || {};
    add(item.title || item.passage_id,
        `supports ${formatScore(probs.SUPPORTS)} · contradicts ${formatScore(probs.REFUTES)} · ` +
        `neither ${formatScore(probs["NOT ENOUGH INFO"])} · relevance ${formatScore(item.rerank_score)}`);
  }
}

function render(body) {
  const verdict = describeVerdict(body.verdict);
  const box = $("verdict");
  box.replaceChildren(el("span", "verdict-en", verdict.en));
  if (verdict.hi) {
    const hi = el("span", "hi", verdict.hi);
    hi.lang = "hi";
    box.append(hi);
  }
  box.dataset.tone = verdict.tone;
  const note = $("note");
  note.textContent = body.note || "";
  note.hidden = !body.note;

  const claims = $("claims");
  claims.replaceChildren();
  if (!body.claims || body.claims.length === 0) {
    claims.append(el("p", "muted", "No checkable claim was found in this message. Try stating one fact plainly, " +
                                   "for example \"X is the capital of Y.\""));
  }
  const template = $("claim-template");
  for (const claim of body.claims || []) {
    const node = template.content.firstElementChild.cloneNode(true);
    const label = describeLabel(claim.label);
    const labelNode = node.querySelector(".claim-label");
    labelNode.textContent = label.en;
    labelNode.dataset.tone = label.tone;
    node.querySelector(".claim-text").textContent = claim.claim;
    const evidence = claim.evidence || [];
    renderEvidence(node.querySelector(".evidence"), evidence);
    node.querySelector(".no-evidence").hidden = evidence.length > 0;
    renderScores(node.querySelector(".score-list"), {...claim, evidence});
    claims.append(node);
  }
  show("result", true);
  $("result").scrollIntoView({behavior: "smooth", block: "start"});
}

async function check(text) {
  busy = true;
  updateButton();
  show("error", false);
  show("result", false);
  show("progress", true);
  $("progress").scrollIntoView({behavior: "smooth", block: "nearest"});
  const started = Date.now();
  $("elapsed").textContent = "0 s";
  const timer = setInterval(() => {
    $("elapsed").textContent = `${Math.round((Date.now() - started) / 1000)} s`;
  }, 500);
  const controller = new AbortController();
  const abort = setTimeout(() => controller.abort(), CLIENT_TIMEOUT_MS);
  try {
    let response;
    try {
      response = await fetch("/verify", {
        method: "POST",
        // X-VeriFact-Client: a statistics label for the check log (channel "web"), not a credential.
        headers: {"Content-Type": "application/json", "X-VeriFact-Client": "web"},
        body: JSON.stringify({text}),
        signal: controller.signal,
        credentials: "omit",
        cache: "no-store",
      });
    } catch (error) {
      showError(describeError(error.name === "AbortError" ? {timeout: true} : {network: true}));
      return;
    }
    let body = null;
    try {
      body = await response.json();
    } catch {
      body = null;          // e.g. a 502 page from the proxy
    }
    if (!response.ok || !body) {
      showError(describeError({status: response.status, retryAfter: response.headers.get("Retry-After"),
                               detail: body && body.detail}));
      return;
    }
    render(body);
  } finally {
    clearTimeout(abort);
    clearInterval(timer);
    show("progress", false);
    busy = false;
    updateButton();
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = input.value.trim();
  if (!button.disabled && text) check(text);
});
input.addEventListener("input", updateCounter);
for (const chip of document.querySelectorAll("[data-example]")) {
  chip.addEventListener("click", () => {
    input.value = chip.dataset.example;
    updateCounter();
    input.focus();
  });
}
updateCounter();
