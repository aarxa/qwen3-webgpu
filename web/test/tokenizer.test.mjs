// Checks web/engine/tokenizer.js against Hugging Face, using the expected values in
// web/test/tokenizer_cases.json (made by tools/make_tokenizer_cases.py).
//
//   node web/test/tokenizer.test.mjs
//
// For every case: encode gives exactly HF's ids; NFC and the pre-tokenizer on their own give exactly
// HF's output; decode gives exactly HF's string (with and without skipping special tokens);
// decode(encode(text)) is the normalized text; the streaming decoder's pieces join up to decode(ids).
// Chat prompts must equal HF's apply_chat_template output. Works from any directory. Exits 1 on any
// mismatch and shows where the first difference is.

import { readFileSync } from 'node:fs';

// Node warns (MODULE_TYPELESS_PACKAGE_JSON) when it loads an ES module .js file and the nearest
// package.json above it has no "type" field, which happens if there is a stray package.json in a
// parent folder (a home directory, say). It is about the environment, not this code, so hide just
// that warning and let every other one through.
const nodeWarningHandlers = process.listeners('warning');
process.removeAllListeners('warning');
process.on('warning', (w) => {
  if (w.code !== 'MODULE_TYPELESS_PACKAGE_JSON') for (const h of nodeWarningHandlers) h(w);
});
const { Tokenizer, chatPrompt, EOS_IDS, nfc, preTokenize } = await import('../engine/tokenizer.js');

const read = (rel) => readFileSync(new URL(rel, import.meta.url), 'utf8');
const MODEL = '../../models/Qwen3-0.6B/';

// ---------------------------------------------------------------------------------------------
// Load

let t0 = performance.now();
const json = JSON.parse(read(MODEL + 'tokenizer.json'));
const tParse = performance.now() - t0;
t0 = performance.now();
const tok = Tokenizer.fromJSON(json);
const tBuild = performance.now() - t0;
const cases = JSON.parse(read('./tokenizer_cases.json'));
const genConfig = JSON.parse(read(MODEL + 'generation_config.json'));

// ---------------------------------------------------------------------------------------------
// Speed, measured first so the pre-token cache starts empty: ~10k characters of real text.

const speedText = cases.encode
  .filter((c) => c.name.startsWith('long/'))
  .map((c) => c.text)
  .join('\n')
  .slice(0, 10_000);
t0 = performance.now();
const speedIds = tok.encode(speedText);
const tCold = performance.now() - t0;
const warmRuns = [];
for (let i = 0; i < 7; i++) {
  t0 = performance.now();
  tok.encode(speedText);
  warmRuns.push(performance.now() - t0);
}
const tWarm = warmRuns.sort((a, b) => a - b)[3];

// ---------------------------------------------------------------------------------------------
// Helpers

let failures = 0;
const MAX_REPORTS = 12;
const stats = {};

function record(group, ok, report) {
  stats[group] ??= { pass: 0, total: 0 };
  stats[group].total++;
  if (ok) {
    stats[group].pass++;
    return;
  }
  failures++;
  if (failures <= MAX_REPORTS) console.log(report());
  else if (failures === MAX_REPORTS + 1) console.log('(further failures not shown)');
}

function firstDiffIndex(a, b) {
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) if (a[i] !== b[i]) return i;
  return a.length === b.length ? -1 : n;
}

function sameIds(a, b) {
  return firstDiffIndex(a, b) === -1;
}

// "  [i] id "token"" for a window of ids around position i, marking i.
function tokenWindow(ids, i) {
  const parts = [];
  for (let k = Math.max(0, i - 3); k < Math.min(ids.length, i + 4); k++) {
    const mark = k === i ? '>>' : '  ';
    parts.push(`${mark}[${k}] ${ids[k]} ${JSON.stringify(tok.idToToken(ids[k]) ?? null)}`);
  }
  return parts.length ? parts.join('\n      ') : '(nothing at this position)';
}

function idsReport(kind, name, expected, actual, text) {
  const i = firstDiffIndex(expected, actual);
  let s = `FAIL ${kind} ${JSON.stringify(name)}: first difference at token ${i} (expected ${expected.length} tokens, got ${actual.length})`;
  if (text !== undefined) s += `\n    text: ${snippet(text, 0, 160)}`;
  s += `\n    expected:\n      ${tokenWindow(expected, i)}\n    actual:\n      ${tokenWindow(actual, i)}`;
  return s;
}

function snippet(str, at, width = 40) {
  const from = Math.max(0, at - width);
  const to = Math.min(str.length, at + width);
  return (from > 0 ? '...' : '') + JSON.stringify(str.slice(from, to)) + (to < str.length ? '...' : '');
}

function stringReport(kind, name, expected, actual) {
  const i = firstDiffIndex(expected, actual);
  return (
    `FAIL ${kind} ${JSON.stringify(name)}: strings differ at UTF-16 index ${i} (lengths ${expected.length} vs ${actual.length})` +
    `\n    expected: ${snippet(expected, i)}\n    actual:   ${snippet(actual, i)}`
  );
}

function streamDecode(ids, opts) {
  const d = tok.createDecoder(opts);
  let out = '';
  for (const id of ids) out += d.push(id);
  return out + d.flush();
}

// Decode checks shared by encode and decode cases.
function checkDecode(c, ids) {
  const decoded = tok.decode(ids);
  record('decode', decoded === c.decoded, () => stringReport('decode', c.name, c.decoded, decoded));
  const streamed = streamDecode(ids);
  record('stream', streamed === decoded, () => stringReport('stream', c.name, decoded, streamed));
  // HF's skip_special_tokens result is stored only when it differs from the plain decode.
  const expectSkip = c.decoded_skip_special ?? c.decoded;
  const skipped = tok.decode(ids, { skipSpecialTokens: true });
  record('decode', skipped === expectSkip, () => stringReport('decode skipSpecialTokens', c.name, expectSkip, skipped));
  const streamedSkip = streamDecode(ids, { skipSpecialTokens: true });
  record('stream', streamedSkip === skipped, () => stringReport('stream skipSpecialTokens', c.name, skipped, streamedSkip));
}

// ---------------------------------------------------------------------------------------------
// Cases

t0 = performance.now();
let encodedTokens = 0;
for (const c of cases.encode) {
  const ids = tok.encode(c.text);
  encodedTokens += ids.length;
  record('encode', sameIds(c.ids, ids), () => idsReport('encode', c.name, c.ids, ids, c.text));
  // The normalizer and pre-tokenizer on their own, on the whole text (as HF's normalize_str and
  // pre_tokenize_str see it). Different splits can give the same ids, so these are checked directly.
  const normalized = nfc(c.text);
  const expectNormalized = c.normalized ?? c.text;
  record('nfc', normalized === expectNormalized, () => stringReport('nfc', c.name, expectNormalized, normalized));
  if (c.pretokens) {
    const pieces = preTokenize(expectNormalized);
    record('pretokenize', sameIds(c.pretokens, pieces), () => {
      const i = firstDiffIndex(c.pretokens, pieces);
      const show = (arr) => JSON.stringify(arr.slice(Math.max(0, i - 2), i + 3));
      return `FAIL pretokenize ${JSON.stringify(c.name)}: first difference at piece ${i}\n    expected: ${show(c.pretokens)}\n    actual:   ${show(pieces)}`;
    });
  }
  // Round trip: decoding what we encoded gives back the text as normalized (NFC between added tokens).
  const back = tok.decode(ids);
  const seen = tok.normalize(c.text);
  record('roundtrip', back === seen, () => stringReport('roundtrip', c.name, seen, back));
  checkDecode(c, c.ids);
}
const tEncodeAll = performance.now() - t0;

for (const c of cases.decode) checkDecode(c, c.ids);

for (const c of cases.chat) {
  const text = chatPrompt(c.messages, { thinking: c.thinking, addGenerationPrompt: c.add_generation_prompt });
  record('chat', text === c.text, () => stringReport('chat', c.name, c.text, text));
  const ids = tok.encode(text);
  record('chat', sameIds(c.ids, ids), () => idsReport('chat ids', c.name, c.ids, ids));
}

// Stop tokens and basic lookups.
const expectEos = [genConfig.eos_token_id].flat();
record('misc', sameIds(EOS_IDS, expectEos), () => `FAIL EOS_IDS ${EOS_IDS} vs generation_config ${expectEos}`);
record('misc', sameIds(tok.eosIds, expectEos), () => `FAIL tok.eosIds ${tok.eosIds} vs generation_config ${expectEos}`);
record('misc', tok.vocabSize === 151669, () => `FAIL vocabSize ${tok.vocabSize}, expected 151669`);
record('misc', tok.idToToken(151645) === '<|im_end|>' && tok.tokenToId('<think>') === 151667, () => 'FAIL added token lookup');
record('misc', tok.idToToken(151669) === undefined && tok.decode([151669, -1, 1.5]) === '', () => 'FAIL unknown ids');
// JS strings can hold a lone surrogate, which no UTF-8 text (so no HF case) can. It is encoded as
// U+FFFD, as TextEncoder does.
record('misc', sameIds(tok.encode('a\ud800b\udc00'), tok.encode('a\ufffdb\ufffd')), () => 'FAIL lone surrogate');

// ---------------------------------------------------------------------------------------------
// Summary

const line = (group, label) => {
  const s = stats[group] ?? { pass: 0, total: 0 };
  return `  ${label.padEnd(12)} ${s.pass}/${s.total}`;
};
console.log(`tokenizer.json: parse ${tParse.toFixed(0)} ms, build ${tBuild.toFixed(0)} ms (vocab ${tok.vocabSize})`);
console.log(
  `cases (tokenizers ${cases.meta.tokenizers}, transformers ${cases.meta.transformers}): ` +
    `${cases.encode.length} encode (${encodedTokens} tokens, ${tEncodeAll.toFixed(0)} ms incl. checks), ` +
    `${cases.decode.length} decode-only, ${cases.chat.length} chat`,
);
console.log(line('encode', 'encode'));
console.log(line('nfc', 'nfc'));
console.log(line('pretokenize', 'pretokenize'));
console.log(line('roundtrip', 'roundtrip'));
console.log(line('decode', 'decode'));
console.log(line('stream', 'stream'));
console.log(line('chat', 'chat'));
console.log(line('misc', 'misc'));
console.log(
  `speed: ${speedText.length} chars -> ${speedIds.length} tokens, cold ${tCold.toFixed(1)} ms, warm ${tWarm.toFixed(1)} ms ` +
    `(${Math.round(speedText.length / tCold)} chars/ms cold)`,
);
const checks = Object.values(stats).reduce((n, s) => n + s.total, 0);
if (failures) {
  console.log(`FAIL: ${failures} of ${checks} checks failed`);
  process.exit(1);
}
console.log(`PASS: all ${checks} checks match Hugging Face`);
