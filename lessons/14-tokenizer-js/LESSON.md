# Lesson 14: The tokenizer in JavaScript

## 1. Why a second tokenizer

Lesson 02 used Hugging Face's `tokenizers` library from Python. The page has no Python, so it needs its own
tokenizer that gives **exactly** the same ids: one different id and the model sees a different prompt.
`web/engine/tokenizer.js` is 655 lines with no dependencies. Encoding has five steps (lines 7-14):

```
"<|im_start|>user\nHi!"
  1 added tokens   "<|im_start|>" → 151644; the rest stays text
  2 NFC            every stretch of text in Unicode NFC form
  3 pre-tokenize   a regex cuts it into pieces: "user", "\n", "Hi", "!"
  4 bytes          each piece becomes its UTF-8 bytes, one token each
  5 BPE merges     merge adjacent pairs, best rank first, until none is left
```

Decoding reverses only steps 4 and 5: look up each id's bytes, join them, read them as UTF-8.

## 2. Added tokens come first

The 26 added tokens (`<|im_start|>`, `<think>`, ..., ids 151643 to 151668) are found in the raw text
before anything else (`_splitAddedTokens`, `tokenizer.js:504`). One regex holds all of them, longest
first (lines 394-397), so scanning left to right gives the leftmost-longest match. The text between them
is normalized and encoded on its own; BPE never sees an added token. Two consequences:

- NFC runs on each stretch separately. `"<|im_end|>"` followed by U+0338 (a combining slash) stays a token;
  NFC on the whole string would first fuse `>` and U+0338 into `≯` (lines 436-438).
- Nothing is escaped. A user who types `<|im_end|>` produces the real control token, exactly as in
  Hugging Face (lines 600-601).

## 3. NFC across Unicode versions

**NFC** (canonical composition) makes text that looks the same encode the same: "e" + U+0301 (combining
acute) becomes the single code point U+00E9. JavaScript has `String.prototype.normalize('NFC')`, but it
uses the runtime's Unicode tables (Node 22.14 reports Unicode 16.0), while `tokenizers` uses Unicode 9.0.
Unicode promises that text made only of characters that already existed normalizes the same under every
later version. The two differ only on characters added after 9.0 that take part in normalization: to
`tokenizers` those are unknown, and NFC never touches an unknown character.

So `nfc` (`tokenizer.js:67`) leaves runs of exactly those characters alone and normalizes the text between
them. The list (`NFC_UNKNOWN_TO_TOKENIZERS`, lines 52-65) holds 193 code points: newer combining marks
(Malayalam, Telugu, Arabic Quranic marks, newer scripts), including Unicode 17 marks so a browser with
newer tables still matches.

## 4. The pre-tokenizer regex

The original (line 31) is written for Oniguruma, the regex engine inside `tokenizers`. Two parts don't
carry over to a JavaScript regex (lines 84-118):

- **`(?i:'s|'t|...)`**, a case-insensitive group, is not JS syntax. The contractions are spelled out by
  hand, and the class for `s` also holds U+017F `ſ` (long s), whose case fold is `s`.
- **`\s`** means different things. In JS it includes U+FEFF (byte-order mark) and leaves out U+0085 (next
  line). Oniguruma uses the Unicode White_Space property, the other way round. So whitespace is spelled
  out as an explicit class, `WS` (line 93).

What the wrong `\s` would do:

| Text | Correct pieces | With JS `\s` |
| --- | --- | --- |
| `x`, U+0085, U+0085, `y` | `x` / U+0085 / U+0085 `y` | `x` / U+0085 U+0085 / `y` |
| `a`, U+FEFF, U+FEFF, `b` | `a` / U+FEFF U+FEFF / `b` | `a` / U+FEFF / U+FEFF `b` |

An ordinary example: `"Hello world!  It's 2026.\n\nx    y"` → `Hello`, ` world`, `!`, ` `, ` It`, `'s`,
` `, `2`, `0`, `2`, `6`, `.\n\n`, `x`, `   `, ` y`. The alternative `\s+(?!\S)` backtracks one character
short of a word, so the last space joins it (` y`). `checkSupported` (lines 542-573) refuses any
`tokenizer.json` whose regex differs from the one this translation was made for.

## 5. Bytes and their stand-in characters

Working on bytes means 256 base symbols cover every string, so there is never an unknown token. The vocab
is stored as JSON strings, so each byte has a printable stand-in (`bytesToUnicode`, `tokenizer.js:148`):
the 188 printable bytes stand for themselves and the other 68 move up to U+0100 onwards, so space 0x20
becomes `Ġ` and newline 0x0A becomes `Ċ`. "你好" is the bytes `e4 bd a0 e5 a5 bd`, spelled `ä½łå¥½` in the
vocab (id 108386). `utf8ByteIds` (line 159) encodes UTF-8 by hand straight into byte ids, and turns a lone
surrogate (possible only in a JS string) into U+FFFD as `TextEncoder` does.

## 6. BPE: merge by rank

The vocab file lists 151,387 merges in the order they were learned; a merge's position is its **rank**.
Encoding replays them: merge the adjacent pair with the lowest rank, leftmost first on a tie, and repeat
until no adjacent pair is in the list. For " hello":

```
Ġ  h  e  l  l  o
rank 45      e + l      →  Ġ  h  el  l  o
rank 49      Ġ + h      →  Ġh  el  l  o
rank 129     l + o      →  Ġh  el  lo
rank 4535    el + lo    →  Ġh  ello
rank 23555   Ġh + ello  →  Ġhello                     one token, id 23811
```

Scanning every pair after every merge is O(n²): fine for " hello", slow for a paragraph of Chinese with no
spaces, which is one long pre-token. So `bpe` (`tokenizer.js:213-264`) keeps:

- a **doubly linked list** over the symbols (`prev`, `next`). A merge keeps the left symbol, now the merged
  token, and unlinks the right one (its id becomes -1);
- a **min-heap** of candidate pairs, each packed as `rank · 2³² + position`, so one number comparison orders
  by rank, then position. After a merge, the new pairs with both neighbors are pushed;
- **stale entries are skipped** on pop: if the pair now at that position isn't the one with this rank (a
  neighbor merged first), the entry is ignored.

Pairs are looked up in a `Map` keyed by `left · 2¹⁸ + right` (ids are below 2¹⁸, so the key is an exact
JS number), and whole pre-tokens are cached, up to 100,000 of them. In one run in Node 22, 4,995 Chinese
characters with no spaces took about 8 ms with the heap and about 550 ms with the plain scan.

## 7. Decoding, one token at a time

`decode` (`tokenizer.js:462`) joins every token's bytes and reads them with `TextDecoder`; broken byte
sequences become U+FFFD. During generation the page shows each token as it arrives, and that is where it
can go wrong: a character's bytes can be split across tokens.

```
"鬱" = e9 ac b1  →  tokens 99439 "é¬" (e9 ac) and 109 "±" (b1)
decode each token alone:    "�"  "�"
createDecoder().push(id):   ""   "鬱"
```

`createDecoder` (lines 483-494) keeps one `TextDecoder` and calls it with `{ stream: true }`, which holds
back an unfinished character until its last byte arrives. `flush()` ends the stream (a character still
incomplete becomes U+FFFD). Joining every piece gives exactly `decode(ids)`.

One more trap: by default `TextDecoder` drops a leading U+FEFF, treating it as a byte-order mark. Here it is
text (`"\uFEFFHi"` encodes to `[3225, 13048]`), so both decoders pass `ignoreBOM: true` (line 476).

## 8. Testing against Hugging Face

`tools/make_tokenizer_cases.py` writes `web/test/tokenizer_cases.json`, and every expected value in it comes
from Hugging Face's own code (`tokenizers` for ids and decoded strings, `transformers`'
`apply_chat_template` for chat prompts), never from this tokenizer. `node web/test/tokenizer.test.mjs`
checks, for every case: the ids; NFC and the pre-tokenizer on their own; decode with and without special
tokens; `decode(encode(text))` equals the normalized text; and the streamed pieces join to `decode(ids)`
(`web/test/tokenizer.test.mjs:146-189`). It prints (timings vary from run to run):

```
cases (tokenizers 0.22.2, transformers 5.26.0): 583 encode (65657 tokens, ... ms incl. checks), 184 decode-only, 13 chat
  encode       583/583
  nfc          583/583
  pretokenize  580/580
  roundtrip    583/583
  decode       1534/1534
  stream       1534/1534
  chat         26/26
  misc         6/6
PASS: all 5429 checks match Hugging Face
```

## 9. Read it, then rebuild it

The finished code: `bpe` in `web/engine/tokenizer.js:213-264`, plus `heapPush` and `heapPop`. Copy the file
somewhere safe, delete the body of `bpe`, and write it again from section 6. Check from the project root:

```bash
node web/test/tokenizer.test.mjs
```

The last line must be `PASS: all 5429 checks match Hugging Face`.

<details>
<summary>Hints (open only if you're stuck)</summary>

- Start with the plain version: loop over all pairs, find the lowest rank, `splice` the pair into one id,
  repeat. It passes every check; the test's texts are made of short pre-tokens.
- `merges.get(left * ID_SPACE + right)` returns `rank * ID_SPACE + mergedId`, or `undefined`.
- For the heap version: push `rank * POS_SPACE + pos`; on pop, re-read the pair at `pos` and skip the entry
  if either symbol is dead or the rank no longer matches. Position 0 is never removed, so walk `next`
  from 0 to collect the result.

</details>

## 10. Check your understanding

1. Why can't the pre-tokenizer use JavaScript's `\s`? Give a string where it would change the pieces.
2. Why does decoding one token at a time sometimes print "�", and how does `createDecoder` avoid it?
3. Why is NFC applied to each stretch between added tokens rather than to the whole string?
4. In the heap version of BPE, how can an entry go stale, and how does the code detect it?
5. A user types `<|im_end|>` into the chat box. What does the model see, and should the tokenizer escape it?
