// Pure functions for the VeriFact page: no DOM, no network, so they can be tested with `node --test`
// (tests/web/logic.test.mjs). app.js does the wiring.

export const MAX_CHARS = 2000;        // api.max_chars (after cleaning); the server has the final say
export const CLIENT_TIMEOUT_MS = 45000; // the API gives up at 30 s (504); this only catches a hung connection

// Message verdicts (src/verifact/pipeline/aggregate.py), in plain language.
export const VERDICTS = {
  "TRUE": {tone: "true", en: "Supported by the evidence found", hi: "मिले सबूत इसका समर्थन करते हैं"},
  "FALSE": {tone: "false", en: "Contradicted by the evidence found", hi: "मिले सबूत इसका खंडन करते हैं"},
  "PARTLY VERIFIED": {tone: "partly", en: "Partly supported by the evidence found", hi: "आंशिक रूप से समर्थित"},
  "UNVERIFIED": {tone: "unverified", en: "Not enough evidence to decide", hi: "तय करने के लिए पर्याप्त सबूत नहीं"},
};

// Per-claim labels (src/verifact/labels.py).
export const CLAIM_LABELS = {
  "SUPPORTS": {tone: "true", en: "Supported"},
  "REFUTES": {tone: "false", en: "Contradicted"},
  "NOT ENOUGH INFO": {tone: "unverified", en: "Not enough evidence"},
};

export function describeVerdict(verdict) {
  return VERDICTS[verdict] || {tone: "unverified", en: String(verdict || "Unknown result"), hi: ""};
}

export function describeLabel(label) {
  return CLAIM_LABELS[label] || {tone: "unverified", en: String(label || "Unknown")};
}

// Retry-After is either a number of seconds or an HTTP date. Returns whole seconds (>= 1), or null.
export function parseRetryAfter(value, now = Date.now()) {
  if (value === null || value === undefined || value === "") return null;
  const text = String(value).trim();
  if (/^\d+$/.test(text)) return Math.max(1, parseInt(text, 10));
  const when = Date.parse(text);
  if (Number.isNaN(when)) return null;
  return Math.max(1, Math.ceil((when - now) / 1000));
}

// What to tell the user about a failed check. `failure` is one of:
//   {status, retryAfter, detail}   an HTTP error response
//   {network: true}                 no response at all (offline, DNS, the server is down)
//   {timeout: true}                 our own CLIENT_TIMEOUT_MS ran out
// Returns {title, text, waitSeconds}: waitSeconds > 0 means "keep the button off for that long".
export function describeError(failure) {
  if (failure.timeout) {
    return {title: "This is taking too long", text: "The server didn't answer in time. Please try again in a minute.",
            waitSeconds: 0};
  }
  if (failure.network) {
    return {title: "Can't reach the server",
            text: "Check your internet connection. If it works, the server may be restarting: try again in a minute.",
            waitSeconds: 0};
  }
  const wait = parseRetryAfter(failure.retryAfter);
  switch (failure.status) {
    case 429:
      return {title: "Too many checks for now",
              text: `Each connection can run a few checks a minute. Try again in ${wait || 60} s.`,
              waitSeconds: wait || 60};
    case 503:
      return {title: "The server is busy",
              text: `Other people's checks are running. Try again in ${wait || 10} s.`,
              waitSeconds: wait || 10};
    case 504:
      return {title: "The check took too long",
              text: "Checks usually take 8–10 s, but the first ones after a restart can be slower. Please try again.",
              waitSeconds: 0};
    case 413:
      return {title: "The message is too long", text: `Please shorten it to at most ${MAX_CHARS} characters.`,
              waitSeconds: 0};
    case 422:
      return {title: "This message can't be checked",
              text: typeof failure.detail === "string" && failure.detail.includes("longer than")
                ? `It is longer than ${MAX_CHARS} characters. Please shorten it.`
                : `Please enter some text (at most ${MAX_CHARS} characters).`,
              waitSeconds: 0};
    case 502:
      return {title: "The server is restarting", text: "Please try again in a minute.", waitSeconds: 0};
    default:
      return {title: "Something went wrong", text: "The server couldn't finish this check. Please try again later.",
              waitSeconds: 0};
  }
}

// Only http(s) links from the API are shown as links; anything else (javascript:, data:) is dropped.
export function safeUrl(url) {
  if (typeof url !== "string") return null;
  try {
    const parsed = new URL(url);
    return parsed.protocol === "https:" || parsed.protocol === "http:" ? parsed.href : null;
  } catch {
    return null;
  }
}

// The licence line for a passage. Wikipedia's CC BY-SA needs attribution and a link to the licence.
export function licenceOf(evidence) {
  if (evidence.source === "wikipedia") {
    return {text: "Excerpt from Wikipedia, CC BY-SA 4.0", url: "https://creativecommons.org/licenses/by-sa/4.0/"};
  }
  if (evidence.source === "demo") return {text: "Demo passage written for VeriFact", url: null};
  return {text: evidence.licence ? `Licence: ${evidence.licence}` : "Licence not stated", url: null};
}

// Model scores for the "details" part, rounded; never presented as probabilities.
export function formatScore(value) {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(2) : "–";
}

// Counts Unicode code points, like the server's Python len(); text.length would count UTF-16 units instead.
export function charCount(text) {
  return Array.from(text || "").length;
}
