// Qwen3 tokenizer, written from scratch: byte-level BPE, no dependencies.
// Works in the browser and in Node 22 (uses only fetch, TextDecoder and String.prototype.normalize).
//
// Text -> token ids happens in five steps. Each one copies what Hugging Face's `tokenizers` library
// does with Qwen3's tokenizer.json, so the ids come out identical:
//
//   1. Added tokens   "<|im_start|>", "<think>", ... are cut out of the raw text first and become
//                     one id each. Nothing below ever sees them.
//   2. Normalize      every remaining stretch of text is put in Unicode NFC form.
//   3. Pre-tokenize   a regex chops each stretch into "words" (pre-tokens). BPE never merges across
//                     two pre-tokens, so a token can never span " the" and "." for example.
//   4. Byte-level     each pre-token becomes its UTF-8 bytes; every byte is a token on its own.
//   5. BPE merges     adjacent pairs are merged, best-ranked pair first, until no pair in the
//                     merge list is left. The surviving pieces are the tokens.
//
// Decoding is the reverse of steps 4-5 only: look up each id's bytes, join them, read as UTF-8.
//
// Usage:
//   const tok = await Tokenizer.fromUrl('/models/Qwen3-0.6B/tokenizer.json');
//   const ids = tok.encode(chatPrompt([{ role: 'user', content: 'Hi!' }]));
//   const out = tok.createDecoder();
//   for (const id of generated) textSoFar += out.push(id);  textSoFar += out.flush();

// <|im_end|> ends an assistant turn; <|endoftext|> ends a document. Generation should stop on either
// (generation_config.json lists both). Tokenizer#eosIds looks the same ids up by name.
export const EOS_IDS = [151645, 151643];

// The exact pre-tokenizer regex in Qwen3's tokenizer.json (identical to Qwen2/2.5). fromJSON refuses
// a tokenizer.json with a different one, because the hand translation below would then be wrong.
const HF_PRETOKENIZE_REGEX =
  "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

// ---------------------------------------------------------------------------------------------
// Step 2: NFC, the way `tokenizers` does it.
//
// NFC (canonical composition) makes text that looks the same encode the same: "é" can be stored as
// one code point U+00E9 or as "e" + U+0301 (combining acute), and NFC turns both into U+00E9. It also
// sorts runs of combining marks into a standard order.
//
// String.prototype.normalize('NFC') does this with the browser's own Unicode tables (Unicode 16 in
// Node 22). The Rust library inside `tokenizers` uses Unicode 9.0 tables (2016). Unicode promises
// that normalizing text made only of characters that already existed gives the same result under
// every later version, so the two agree on almost everything. They differ only on characters that
// were added after 9.0 and take part in normalization: about 190 combining marks (Malayalam,
// Telugu, Arabic Quranic marks, newer scripts) and a few new composed letters. To `tokenizers` these
// are unknown characters, and NFC never touches an unknown character: it is not reordered, it does
// not combine with anything, and marks cannot move across it.
//
// So: leave exactly those characters alone, and normalize the text between them. Found by comparing
// both normalizers on every code point; the list includes Unicode 17 marks so a browser with newer
// tables than Node's still matches.
const NFC_UNKNOWN_TO_TOKENIZERS = new RegExp(
  '[' +
    '\\u07fd\\u0897-\\u089f\\u08ca-\\u08d3\\u09fe\\u0c3c\\u0d3b\\u0d3c\\u0eba\\u1715\\u1abf-\\u1add\\u1ae0-\\u1aeb' +
    '\\u1df6-\\u1dfa\\ua82c\\u{105c9}\\u{105d2}\\u{105da}\\u{105e4}\\u{10d24}-\\u{10d27}\\u{10d69}-\\u{10d6d}' +
    '\\u{10eab}\\u{10eac}\\u{10efa}\\u{10efb}\\u{10efd}-\\u{10eff}\\u{10f46}-\\u{10f50}\\u{10f82}-\\u{10f85}' +
    '\\u{11070}\\u{1133b}\\u{11382}-\\u{11385}\\u{1138b}\\u{1138e}\\u{11390}\\u{11391}\\u{113b8}\\u{113bb}' +
    '\\u{113c2}\\u{113c5}\\u{113c7}-\\u{113c9}\\u{113ce}-\\u{113d0}\\u{1145e}\\u{11839}\\u{1183a}\\u{11930}' +
    '\\u{11935}\\u{11938}\\u{1193d}\\u{1193e}\\u{11943}\\u{119e0}\\u{11a34}\\u{11a47}\\u{11a99}\\u{11d42}' +
    '\\u{11d44}\\u{11d45}\\u{11d97}\\u{11f41}\\u{11f42}\\u{1611e}-\\u{16129}\\u{1612f}\\u{16d63}' +
    '\\u{16d67}-\\u{16d6a}\\u{16ff0}\\u{16ff1}\\u{1e08f}\\u{1e130}-\\u{1e136}\\u{1e2ae}\\u{1e2ec}-\\u{1e2ef}' +
    '\\u{1e4ec}-\\u{1e4ef}\\u{1e5ee}\\u{1e5ef}\\u{1e6e3}\\u{1e6e6}\\u{1e6ee}\\u{1e6ef}\\u{1e6f5}' +
    ']+',
  'gu',
);

export function nfc(text) {
  const re = NFC_UNKNOWN_TO_TOKENIZERS;
  re.lastIndex = 0;
  let m = re.exec(text);
  if (m === null) return text.normalize('NFC'); // the usual case
  let out = '';
  let end = 0;
  for (; m !== null; m = re.exec(text)) {
    out += text.slice(end, m.index).normalize('NFC') + m[0];
    end = re.lastIndex;
  }
  return out + text.slice(end).normalize('NFC');
}

// ---------------------------------------------------------------------------------------------
// Step 3: the pre-tokenizer regex, translated to JavaScript.
//
// The original is written for Oniguruma (the regex engine inside `tokenizers`). Two things do not
// carry over to a JS regex unchanged:
//
// * `\s`. JS's \s includes U+FEFF (zero-width no-break space / byte-order mark) and leaves out
//   U+0085 (next line). Oniguruma uses the Unicode White_Space property, which is the other way
//   round. So whitespace is spelled out as an explicit class: exactly White_Space.
// * `(?i:...)`, a case-insensitive group, is not JS syntax. The contractions are expanded by hand.
//   Case-insensitive 's' also matches U+017F 'ſ' (long s, whose case fold is 's'), and
//   Oniguruma does match "'ſ" as a contraction, so it is in the class too.
const WS = '\\t\\n\\v\\f\\r \\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000';

export const PRETOKENIZE_REGEX = new RegExp(
  [
    // 's 't 're 've 'm 'll 'd in any case, split off the word before them: "don't" -> "don", "'t".
    "'(?:[sS\\u017f]|[tT]|[rR][eE]|[vV][eE]|[mM]|[lL][lL]|[dD])",
    // A run of letters, plus at most one non-letter, non-digit, non-newline character in front.
    // That character is usually a space: " hello" is one pre-token, which is why most word tokens
    // in the vocab start with 'Ġ' (the stand-in for a space, see step 4).
    '[^\\r\\n\\p{L}\\p{N}]?\\p{L}+',
    // One digit. Numbers are always split into single digits ("2026" -> 2, 0, 2, 6), so the model
    // never sees multi-digit number tokens.
    '\\p{N}',
    // A run of punctuation/symbols, optionally with one space in front and newlines after.
    ` ?[^${WS}\\p{L}\\p{N}]+[\\r\\n]*`,
    // Whitespace that ends in newlines ("  \n\n" stays together).
    `[${WS}]*[\\r\\n]+`,
    // A whitespace run that is not followed by a non-space character. Backtracking makes this stop
    // one character short of a following word, leaving that last space to join the word as " word".
    // So "x    y" becomes "x", "   ", " y".
    `[${WS}]+(?![^${WS}])`,
    // Any other whitespace (only reached at the very end of a whitespace run).
    `[${WS}]+`,
  ].join('|'),
  'gu', // u: \p{L} (any letter) and \p{N} (any number) need Unicode mode
);

// Split one stretch of (normalized) text into pre-tokens. Every character is covered by one of the
// alternatives above, so in practice the matches tile the text. Any gap would still be kept as its
// own piece, the way Hugging Face's Split(behavior: "Isolated") does it.
export function preTokenize(text) {
  const pieces = [];
  const re = PRETOKENIZE_REGEX;
  re.lastIndex = 0;
  let end = 0;
  let m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > end) pieces.push(text.slice(end, m.index));
    pieces.push(m[0]);
    end = re.lastIndex;
  }
  if (end < text.length) pieces.push(text.slice(end));
  return pieces;
}

// ---------------------------------------------------------------------------------------------
// Step 4: bytes and the characters that stand in for them (GPT-2's bytes_to_unicode).
//
// Working on UTF-8 bytes instead of characters means 256 base symbols cover every possible string,
// so there is no "unknown token". But the vocab is stored as JSON strings, and raw bytes such as
// 0x20 (space) or 0x0A (newline) are awkward to read there. So each byte is given a printable
// stand-in character: the 188 bytes that are already printable map to themselves ('a' -> 'a'), and
// the other 68 are moved up to U+0100 onwards in order. Space 0x20 becomes 'Ġ' (U+0120) and newline
// 0x0A becomes 'Ċ' (U+010A). The vocab entry "Ġhello" is therefore the bytes of " hello", and
// "ä½łå¥½" is the six UTF-8 bytes of "你好".
function bytesToUnicode() {
  const table = new Array(256);
  const printable = (b) => (b >= 0x21 && b <= 0x7e) || (b >= 0xa1 && b <= 0xac) || (b >= 0xae && b <= 0xff);
  let next = 256;
  for (let b = 0; b < 256; b++) table[b] = String.fromCharCode(printable(b) ? b : next++);
  return table; // table[byte] = its stand-in character
}

// UTF-8 encode a string straight into the token ids of its bytes (the starting symbols for BPE).
// Written out by hand because it runs for every pre-token; TextEncoder would allocate an extra array
// each time. A lone surrogate (only possible in a JS string) becomes U+FFFD, as TextEncoder does.
function utf8ByteIds(str, byteToId) {
  const out = [];
  for (let i = 0; i < str.length; i++) {
    let cp = str.charCodeAt(i);
    if (cp >= 0xd800 && cp <= 0xdbff && i + 1 < str.length) {
      const lo = str.charCodeAt(i + 1);
      if (lo >= 0xdc00 && lo <= 0xdfff) {
        cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
        i++;
      }
    }
    if (cp >= 0xd800 && cp <= 0xdfff) cp = 0xfffd;
    if (cp < 0x80) {
      out.push(byteToId[cp]);
    } else if (cp < 0x800) {
      out.push(byteToId[0xc0 | (cp >> 6)], byteToId[0x80 | (cp & 63)]);
    } else if (cp < 0x10000) {
      out.push(byteToId[0xe0 | (cp >> 12)], byteToId[0x80 | ((cp >> 6) & 63)], byteToId[0x80 | (cp & 63)]);
    } else {
      out.push(
        byteToId[0xf0 | (cp >> 18)],
        byteToId[0x80 | ((cp >> 12) & 63)],
        byteToId[0x80 | ((cp >> 6) & 63)],
        byteToId[0x80 | (cp & 63)],
      );
    }
  }
  return out;
}

// ---------------------------------------------------------------------------------------------
// Step 5: BPE.
//
// The merge list was learned during training: start from bytes, find the most frequent adjacent
// pair in the training data, glue it into a new token, record it, repeat ~151k times. A merge's
// position in that list is its rank (0 = learned first = most frequent).
//
// To tokenize a pre-token we replay that process: look at all adjacent pairs, merge the one with
// the lowest rank, and repeat until no adjacent pair appears in the merge list. When the same pair
// occurs more than once, the leftmost goes first. That is the whole algorithm.
//
// Scanning every pair after every merge is O(n^2), which is fine for "Ġhello" but slow for a
// paragraph of Chinese with no spaces (one pre-token, thousands of bytes). So, like `tokenizers`,
// this keeps the candidate pairs in a min-heap ordered by (rank, position) and the symbols in a
// linked list. Heap entries can go stale when a neighbour merges first; those are skipped on pop.

// Merges are looked up by pair of ids. Ids are < 2^18, so a pair packs into one number,
// left * 2^18 + right, and so does the answer, rank * 2^18 + mergedId. Both stay well below 2^53,
// so they are exact JS numbers and make fast Map keys.
const ID_SPACE = 2 ** 18;
// Heap entries pack (rank, position) as rank * 2^32 + position, so comparing two numbers compares
// rank first and position second, exactly the order wanted.
const POS_SPACE = 2 ** 32;

function bpe(symbols, merges) {
  const n = symbols.length;
  if (n < 2) return symbols;

  // Doubly linked list over the symbol array. A merge keeps the left symbol (now the merged token)
  // and unlinks the right one, which is marked dead with id -1.
  const ids = symbols;
  const prev = new Int32Array(n);
  const next = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    prev[i] = i - 1;
    next[i] = i + 1 < n ? i + 1 : -1;
  }

  const heap = [];
  const pushPairAt = (pos) => {
    const right = next[pos];
    if (right < 0) return;
    const m = merges.get(ids[pos] * ID_SPACE + ids[right]);
    if (m !== undefined) heapPush(heap, Math.floor(m / ID_SPACE) * POS_SPACE + pos);
  };
  for (let i = 0; i < n - 1; i++) pushPairAt(i);

  while (heap.length > 0) {
    const top = heapPop(heap);
    const rank = Math.floor(top / POS_SPACE);
    const pos = top - rank * POS_SPACE;
    // Stale entry? The left symbol may have been merged into its own left neighbour, or either
    // symbol may have changed since the entry was pushed. If the pair now at `pos` is not the one
    // with this rank, skip it (the new pair, if mergeable, was pushed when it was formed).
    if (ids[pos] < 0) continue;
    const right = next[pos];
    if (right < 0) continue;
    const m = merges.get(ids[pos] * ID_SPACE + ids[right]);
    if (m === undefined || Math.floor(m / ID_SPACE) !== rank) continue;

    // Merge: the left symbol becomes the merged token, the right one leaves the list.
    ids[pos] = m % ID_SPACE;
    ids[right] = -1;
    next[pos] = next[right];
    if (next[right] >= 0) prev[next[right]] = pos;

    // The merged token forms new pairs with both neighbours; they may be mergeable now.
    if (prev[pos] >= 0) pushPairAt(prev[pos]);
    pushPairAt(pos);
  }

  // Position 0 is never removed (only right-hand symbols are), so walk the list from there.
  const out = [];
  for (let i = 0; i >= 0; i = next[i]) out.push(ids[i]);
  return out;
}

// A small binary min-heap of numbers, stored in a plain array.
function heapPush(h, v) {
  let i = h.length;
  h.push(v);
  while (i > 0) {
    const parent = (i - 1) >> 1;
    if (h[parent] <= v) break;
    h[i] = h[parent];
    i = parent;
  }
  h[i] = v;
}

function heapPop(h) {
  const top = h[0];
  const last = h.pop();
  const n = h.length;
  if (n > 0) {
    let i = 0;
    for (;;) {
      let child = 2 * i + 1;
      if (child >= n) break;
      if (child + 1 < n && h[child + 1] < h[child]) child++;
      if (h[child] >= last) break;
      h[i] = h[child];
      i = child;
    }
    h[i] = last;
  }
  return top;
}

// ---------------------------------------------------------------------------------------------

const CACHE_LIMIT = 100_000;

export class Tokenizer {
  // Build from the parsed tokenizer.json (a JSON string also works).
  static fromJSON(json) {
    return new Tokenizer(typeof json === 'string' ? JSON.parse(json) : json);
  }

  // Fetch and parse tokenizer.json (browser, or Node with an http(s) URL).
  static async fromUrl(url, fetchOptions) {
    const res = await fetch(url, fetchOptions);
    if (!res.ok) throw new Error(`fetching ${url} failed: ${res.status} ${res.statusText}`);
    return Tokenizer.fromJSON(await res.json());
  }

  constructor(json) {
    checkSupported(json);
    const model = json.model;

    // --- Vocab: token string -> id, and the reverse. Added tokens share the same id space.
    this._tokenToId = new Map();
    let numIds = 0;
    for (const [token, id] of Object.entries(model.vocab)) {
      this._tokenToId.set(token, id);
      if (id + 1 > numIds) numIds = id + 1;
    }
    this._addedTokens = json.added_tokens.map((t) => ({ id: t.id, content: t.content, special: t.special }));
    for (const t of this._addedTokens) {
      this._tokenToId.set(t.content, t.id);
      if (t.id + 1 > numIds) numIds = t.id + 1;
    }
    if (numIds > ID_SPACE) throw new Error('vocab too large for the 2^18 id packing used here');
    this._idToToken = new Array(numIds);
    for (const [token, id] of this._tokenToId) this._idToToken[id] = token;
    this._special = new Uint8Array(numIds);
    for (const t of this._addedTokens) if (t.special) this._special[t.id] = 1;

    // --- Step 4 tables: byte -> id of its single-byte token, and stand-in character -> byte.
    // Stand-ins are all below U+0144, so the reverse table is a small array indexed by char code.
    const byteChars = bytesToUnicode();
    this._byteToId = byteChars.map((ch) => {
      const id = this._tokenToId.get(ch);
      if (id === undefined) throw new Error(`byte token ${JSON.stringify(ch)} missing from vocab`);
      return id;
    });
    const charToByte = new Int16Array(0x144).fill(-1);
    byteChars.forEach((ch, b) => (charToByte[ch.charCodeAt(0)] = b));

    // --- Step 5 table: (left id, right id) -> (rank, merged id). If a pair appeared twice the later
    // rank would win, as in `tokenizers` (Qwen3's list has no duplicates).
    this._merges = new Map();
    model.merges.forEach((merge, rank) => {
      // Newer tokenizer.json files store a merge as ["a", "b"], older ones as "a b".
      const [a, b] = typeof merge === 'string' ? splitOnce(merge, ' ') : merge;
      const ia = this._tokenToId.get(a);
      const ib = this._tokenToId.get(b);
      const im = this._tokenToId.get(a + b);
      if (ia === undefined || ib === undefined || im === undefined) {
        throw new Error(`merge ${rank} (${a} + ${b}) refers to a token missing from the vocab`);
      }
      this._merges.set(ia * ID_SPACE + ib, rank * ID_SPACE + im);
    });

    // --- Decode table: the bytes of every id, packed into one buffer. Token `id` is
    // _bytes[_offsets[id] .. _offsets[id + 1]]. For vocab tokens, each stand-in character is turned
    // back into its byte. Added tokens are plain text ("<|im_end|>") and are stored as UTF-8. This is
    // the rule of Hugging Face's ByteLevel decoder: map every character back to its byte if all of
    // them are stand-ins, otherwise take the token's UTF-8 as is.
    const utf8 = new TextEncoder();
    let capacity = 0; // 3 bytes per UTF-16 unit is enough even for the UTF-8 fallback
    for (const token of this._idToToken) if (token !== undefined) capacity += 3 * token.length;
    const bytes = new Uint8Array(capacity);
    this._offsets = new Uint32Array(numIds + 1);
    let off = 0;
    for (let id = 0; id < numIds; id++) {
      this._offsets[id] = off;
      const token = this._idToToken[id];
      if (token === undefined) continue; // unused id: decodes to nothing
      let i = 0;
      for (; i < token.length; i++) {
        const code = token.charCodeAt(i);
        const b = code < charToByte.length ? charToByte[code] : -1;
        if (b < 0) break;
        bytes[off + i] = b;
      }
      off += i === token.length ? i : utf8.encodeInto(token, bytes.subarray(off)).written;
    }
    this._offsets[numIds] = off;
    this._bytes = bytes.slice(0, off);
    this._numIds = numIds;

    // --- Step 1: one regex that finds any added token. Longest first, because a JS regex takes the
    // first alternative that matches; together with scanning left to right this gives the
    // leftmost-longest matching that `tokenizers` uses.
    const contents = this._addedTokens.map((t) => t.content).sort((x, y) => y.length - x.length);
    this._addedRegex = contents.length
      ? new RegExp(contents.map((s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|'), 'g')
      : null;

    // Pre-token -> ids. Text repeats a lot (" the", " and", "\n"), so most pre-tokens skip BPE.
    this._cache = new Map();
  }

  // Number of ids this tokenizer knows (151669 for Qwen3). The model's embedding has 151936 rows;
  // ids from 151669 up have no token, so a sampler should never pick them.
  get vocabSize() {
    return this._numIds;
  }

  // Stop ids, looked up by name: [<|im_end|>, <|endoftext|>].
  get eosIds() {
    return ['<|im_end|>', '<|endoftext|>'].map((t) => this._tokenToId.get(t)).filter((id) => id !== undefined);
  }

  // The token string for an id, in the vocab's byte-level spelling ("Ġhello" for " hello"), or the
  // text of an added token ("<|im_end|>"). undefined for an id with no token.
  idToToken(id) {
    return this._idToToken[id];
  }

  tokenToId(token) {
    return this._tokenToId.get(token);
  }

  isSpecial(id) {
    return this._special[id] === 1;
  }

  // Text -> ids.
  encode(text) {
    const ids = [];
    for (const seg of this._splitAddedTokens(text)) {
      if (typeof seg === 'number') {
        ids.push(seg); // an added token
        continue;
      }
      // Step 2: NFC, applied to each stretch between added tokens separately, as `tokenizers` does.
      // (This matters in one odd case: "<|im_end|>" followed by U+0338 stays a token here, while
      // NFC on the whole string would first fuse ">" + U+0338 into "≯".)
      const normalized = nfc(seg);
      for (const piece of preTokenize(normalized)) {
        const pieceIds = this._encodePiece(piece);
        for (let i = 0; i < pieceIds.length; i++) ids.push(pieceIds[i]);
      }
    }
    return ids;
  }

  // The text exactly as encode sees it after normalization: NFC applied between added tokens.
  // decode(encode(text)) === normalize(text) for any well-formed string.
  normalize(text) {
    let out = '';
    for (const seg of this._splitAddedTokens(text)) {
      out += typeof seg === 'number' ? this._idToToken[seg] : nfc(seg);
    }
    return out;
  }

  // Ids -> text. Joins every token's bytes and reads them as UTF-8; invalid or cut-off byte
  // sequences become U+FFFD, the same way Rust's from_utf8_lossy does in `tokenizers`. Unknown ids
  // are skipped (as `tokenizers` does). skipSpecialTokens drops tokens marked special in
  // tokenizer.json (<|im_end|>, <|endoftext|>, ...); <think> and </think> are not special.
  decode(ids, { skipSpecialTokens = false } = {}) {
    let total = 0;
    for (const id of ids) total += this._byteLength(id, skipSpecialTokens);
    const buf = new Uint8Array(total);
    let off = 0;
    for (const id of ids) {
      const len = this._byteLength(id, skipSpecialTokens);
      if (len) {
        const start = this._offsets[id];
        buf.set(this._bytes.subarray(start, start + len), off);
        off += len;
      }
    }
    // ignoreBOM: true keeps a leading U+FEFF; by default TextDecoder would silently drop it.
    return new TextDecoder('utf-8', { ignoreBOM: true }).decode(buf);
  }

  // Streaming decode for generation. A character can be split across tokens (an emoji is 4 bytes and
  // may arrive as 2 + 2), so push() returns only the text that is complete so far and holds back a
  // partial character until the rest arrives. flush() ends the stream (a still-incomplete character
  // becomes U+FFFD). Joining all the pieces gives exactly decode(ids).
  createDecoder({ skipSpecialTokens = false } = {}) {
    const utf8 = new TextDecoder('utf-8', { ignoreBOM: true });
    return {
      push: (id) => {
        const len = this._byteLength(id, skipSpecialTokens);
        if (!len) return '';
        const start = this._offsets[id];
        return utf8.decode(this._bytes.subarray(start, start + len), { stream: true });
      },
      flush: () => utf8.decode(),
    };
  }

  _byteLength(id, skipSpecialTokens) {
    if (!(id >= 0 && id < this._numIds) || !Number.isInteger(id)) return 0;
    if (skipSpecialTokens && this._special[id]) return 0;
    return this._offsets[id + 1] - this._offsets[id];
  }

  // Step 1: split text into plain strings and added-token ids, in order. Matching happens on the
  // raw text, before NFC: these tokens are marked "normalized": false in tokenizer.json.
  _splitAddedTokens(text) {
    const out = [];
    const re = this._addedRegex;
    if (!re) {
      if (text) out.push(text);
      return out;
    }
    re.lastIndex = 0;
    let end = 0;
    let m;
    while ((m = re.exec(text)) !== null) {
      if (m.index > end) out.push(text.slice(end, m.index));
      out.push(this._tokenToId.get(m[0]));
      end = re.lastIndex;
    }
    if (end < text.length) out.push(text.slice(end));
    return out;
  }

  // Steps 4 and 5 for one pre-token, with a cache.
  _encodePiece(piece) {
    let ids = this._cache.get(piece);
    if (ids === undefined) {
      ids = bpe(utf8ByteIds(piece, this._byteToId), this._merges);
      if (this._cache.size >= CACHE_LIMIT) this._cache.clear();
      this._cache.set(piece, ids);
    }
    return ids;
  }
}

function splitOnce(s, sep) {
  const i = s.indexOf(sep);
  return [s.slice(0, i), s.slice(i + sep.length)];
}

// This file implements one specific pipeline. Fail loudly on a tokenizer.json that asks for
// something else, rather than silently producing different ids.
function checkSupported(json) {
  const fail = (what) => {
    throw new Error(`unsupported tokenizer.json: ${what}`);
  };
  const model = json.model || {};
  if (model.type !== 'BPE') fail(`model type ${model.type}`);
  if (model.byte_fallback || model.dropout || model.continuing_subword_prefix || model.end_of_word_suffix) {
    fail('BPE options (byte_fallback/dropout/prefix/suffix)');
  }
  if (model.ignore_merges) fail('ignore_merges');
  if (!json.normalizer || json.normalizer.type !== 'NFC') fail('normalizer must be NFC');
  const pre = json.pre_tokenizer || {};
  const [split, byteLevel] = pre.pretokenizers || [];
  if (
    pre.type !== 'Sequence' ||
    !split ||
    split.type !== 'Split' ||
    split.pattern?.Regex !== HF_PRETOKENIZE_REGEX ||
    split.behavior !== 'Isolated' ||
    split.invert ||
    !byteLevel ||
    byteLevel.type !== 'ByteLevel' ||
    byteLevel.add_prefix_space ||
    byteLevel.use_regex
  ) {
    fail('pre_tokenizer is not Qwen2/Qwen3 style Split + ByteLevel');
  }
  if (!json.decoder || json.decoder.type !== 'ByteLevel') fail('decoder must be ByteLevel');
  for (const t of json.added_tokens || []) {
    if (t.lstrip || t.rstrip || t.single_word || t.normalized) fail(`added token options on ${t.content}`);
  }
}

// ---------------------------------------------------------------------------------------------
// Chat template.
//
// A port of the Jinja chat_template in Qwen3's tokenizer_config.json, for system/user/assistant
// messages (no tools). Matches Hugging Face's
//   apply_chat_template(messages, tokenize=False, add_generation_prompt=..., enable_thinking=...)
// with enable_thinking = thinking. The result goes through encode() as usual; the <|im_start|> etc.
// inside it become single tokens there.
//
//   <|im_start|>system\n{system}<|im_end|>\n        (only if the first message is a system message)
//   <|im_start|>user\n{content}<|im_end|>\n
//   <|im_start|>assistant\n{content}<|im_end|>\n
//   ...
//   <|im_start|>assistant\n                          (the generation prompt)
//   <think>\n\n</think>\n\n                          (only when thinking is false)
//
// With thinking off, the prompt already contains an empty think block, so the model answers
// directly. With thinking on, the model writes "<think>\n...reasoning...\n</think>\n\n" itself.
//
// Assistant messages are rewritten like the template does: reasoning can be given in
// `reasoning_content` or inline as "<think>...</think>" in `content`. It is kept only for assistant
// turns after the last user message; in earlier turns it is dropped (so pass the model's full output
// back as history and the template strips the old reasoning). The last assistant message, if it comes
// after the last user message, always gets a think block, empty or not.
//
// Message text is not escaped, here or in Hugging Face: a user who types "<|im_end|>" produces the
// real control token when the prompt is encoded.
export function chatPrompt(messages, { thinking = false, addGenerationPrompt = true } = {}) {
  if (!Array.isArray(messages) || messages.length === 0) throw new Error('chatPrompt: messages must be a non-empty array');
  const asText = (c) => (typeof c === 'string' ? c : '');
  const lstripNL = (s) => s.replace(/^\n+/, '');
  const rstripNL = (s) => s.replace(/\n+$/, '');
  const last = (arr) => arr[arr.length - 1];

  let out = '';
  if (messages[0].role === 'system') out += '<|im_start|>system\n' + asText(messages[0].content) + '<|im_end|>\n';

  // Index of the last real user query. (The template also skips user messages that are only a
  // <tool_response>; kept for fidelity.)
  let lastQuery = messages.length - 1;
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i];
    if (
      m.role === 'user' &&
      typeof m.content === 'string' &&
      !(m.content.startsWith('<tool_response>') && m.content.endsWith('</tool_response>'))
    ) {
      lastQuery = i;
      break;
    }
  }

  messages.forEach((m, i) => {
    let content = asText(m.content);
    if (m.role === 'user' || (m.role === 'system' && i > 0)) {
      out += '<|im_start|>' + m.role + '\n' + content + '<|im_end|>\n';
    } else if (m.role === 'assistant') {
      let reasoning = '';
      if (typeof m.reasoning_content === 'string') {
        reasoning = m.reasoning_content;
      } else if (content.includes('</think>')) {
        reasoning = lstripNL(last(rstripNL(content.split('</think>')[0]).split('<think>')));
        content = lstripNL(last(content.split('</think>')));
      }
      if (i > lastQuery && (i === messages.length - 1 || reasoning)) {
        out += '<|im_start|>assistant\n<think>\n' + lstripNL(rstripNL(reasoning)) + '\n</think>\n\n' + lstripNL(content);
      } else {
        out += '<|im_start|>assistant\n' + content;
      }
      out += '<|im_end|>\n';
    } else if (m.role !== 'system') {
      throw new Error(`chatPrompt: unsupported role ${JSON.stringify(m.role)} (only system, user, assistant)`);
    }
  });

  if (addGenerationPrompt) {
    out += '<|im_start|>assistant\n';
    if (!thinking) out += '<think>\n\n</think>\n\n';
  }
  return out;
}
