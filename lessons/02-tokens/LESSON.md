# Lesson 2: Text → tokens → vectors

## 1. The big picture

The model never sees letters. Before the first layer runs, a question goes through three steps:

```
"What is the capital of France? Answer in one sentence."
   │  chat template: wrap the message in the layout the model was trained on
   ▼
"<|im_start|>user\nWhat is ... sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
   │  tokenizer: cut the text into pieces, look each piece up in a fixed vocabulary
   ▼
[151644, 872, 198, 3838, 374, 279, 6722, ...]                     24 token ids
   │  embedding: token id k → row k of a [151936, 1024] table
   ▼
an array of shape [24, 1024]                                      what layer 0 reads
```

A **token** is a piece of text that has an id in the vocabulary. The code for all three steps is
`ref/tokenizer.py`, 41 lines.

## 2. The tokenizer: byte-level BPE

`load_tokenizer` (`ref/tokenizer.py:14`) reads `models/Qwen3-0.6B/tokenizer.json` with the Hugging Face
`tokenizers` library. `tok.encode(text).ids` gives the ids and `tok.decode(ids)` turns ids back into text.
The file describes three stages:

1. **Normalize.** Put the text in Unicode NFC form, so "é" is always the same bytes.
2. **Pre-tokenize.** A regular expression cuts the text into word-sized chunks. A leading space stays
   attached to the word after it, each digit is its own chunk, and punctuation runs are kept together:
   `"What is the capital of France? It's 2026."` → `What`, ` is`, ` the`, ` capital`, ` of`, ` France`,
   `?`, ` It`, `'s`, ` `, `2`, `0`, `2`, `6`, `.`
3. **BPE inside each chunk.** BPE (byte-pair encoding) starts from single bytes and keeps merging the
   adjacent pair that has the highest-priority rule in a list of **merges** learned from data.

The vocabulary is exactly 256 single bytes plus one new token per merge: 256 + 151,387 merges = 151,643
regular tokens. Since every byte is a token, any text can be encoded and no "unknown" token is needed.
To make bytes printable, each one has a stand-in character, so a space shows up as `Ġ` and a newline as
`Ċ`. That is why the token for " France" prints as `ĠFrance`.

Small changes give different tokens:

| Text | Ids | Pieces |
| --- | --- | --- |
| `"Paris"` | 59604 | `Paris` |
| `" Paris"` | 12095 | `ĠParis` |
| `"paris"` | 1732, 285 | `par`, `is` |
| `" unbelievable"` | 51129 | `Ġunbelievable` |
| `"unbelievable"` | 359, 31798, 23760 | `un`, `belie`, `vable` |
| `"2026"` | 17, 15, 17, 21 | `2`, `0`, `2`, `6` |
| `"\n\n"` | 271 | `ĊĊ` |

Words usually appear after a space, so the space-first form is the common, cheap one. Qwen adds no
start-of-text token: `"The quick brown fox ..."` encodes to `[785, 3974, ...]`, starting with `The`.

## 3. The chat template

On top of the 151,643 regular tokens, the tokenizer has 26 **special tokens**, ids 151643 to 151668.
BPE never builds them; the tokenizer finds their exact strings in the text first. The ones we need:

| Id | Token | Meaning |
| --- | --- | --- |
| 151643 | `<\|endoftext\|>` | end of a document |
| 151644 | `<\|im_start\|>` | start of a chat turn, followed by the role |
| 151645 | `<\|im_end\|>` | end of a chat turn |
| 151667 / 151668 | `<think>` / `</think>` | around the model's step-by-step reasoning |

Qwen3 was fine-tuned on conversations laid out with these tokens, so a question must be laid out the
same way. `chat_prompt` (`ref/tokenizer.py:18`) builds the text with plain string concatenation:

```
 pos   id      piece                pos   id      piece
   0   151644  <|im_start|>          15   151645  <|im_end|>
   1   872     user                  16   198     Ċ
   2   198     Ċ                     17   151644  <|im_start|>
   3   3838    What                  18   77091   assistant
   4   374     Ġis                   19   198     Ċ
 ...   ...     ...                   20   151667  <think>
  13   11652   Ġsentence             21   271     ĊĊ
  14   13      .                     22   151668  </think>
                                     23   271     ĊĊ
```

The prompt stops right after the start of the assistant's turn; the model's job is to continue it.
Qwen3 can first "think": write its reasoning between `<think>` and `</think>`, then answer. With thinking
off, the template writes an **empty** think block, `<think>\n\n</think>\n\n`, so the reasoning looks
finished and the model answers at once. This is what Hugging Face's `apply_chat_template(...,
enable_thinking=False)` produces, and `./run 02` compares the text with exactly that. When the answer is
done the model writes `<|im_end|>`, which is the stop signal (lesson 8).

`chat_prompt` covers plain user and system messages. The full template in
`models/Qwen3-0.6B/tokenizer_config.json` also handles tool calls and reasoning from earlier turns.

One sharp edge: special-token strings are matched anywhere, so a user who types `<|im_end|>` inside a
message produces the real token 151645, not the characters.

## 4. The embedding lookup

The embedding table `model.embed_tokens.weight` has shape [151936, 1024]: one row of 1,024 learned numbers
per token id. Looking tokens up is just indexing, `table[ids]` (`ref/tokenizer.py:41`, and inside the model
at `ref/model.py:48`). No arithmetic happens, so the result matches Hugging Face exactly.

| Token | Row starts with | RMS of the row |
| --- | --- | --- |
| 9625 `ĠFrance` | 0.0004, −0.0167, 0.0306, 0.0535, … | 0.0267 |
| 151644 `<\|im_start\|>` | 0.0005, −0.1118, 0.0223, 0.0659, … | 0.0118 |

(RMS, root-mean-square, is a vector's typical size; lesson 3 is about it.) The rows are small: over the
whole table their RMS runs from 0.0095 to 0.0431.

The table holds 151,936 × 1,024 = 155,582,464 numbers, 311 MB in bf16 and 26% of the whole model. It has
267 more rows than the tokenizer has ids (151,936 vs 151,669): padding, to a round 1,187 × 128. Those
rows are never looked up, but they still get a score at the output, so code that picks tokens should
ignore them (the GPU engine's `validVocab`, `web/engine/model.js:49`).

The same table comes back at the very end, where it turns the last vector into scores (lesson 8). On the
GPU, the `embed` kernel (`web/engine/kernels.js:46`) copies one bf16 row into a float32 vector, and
`web/engine/tokenizer.js` re-implements this tokenizer from scratch (lesson 14).

## 5. Read it, then rebuild it

`trace.py` in this folder prints every token of the prompt with its id, a few lookalike words, and the
first numbers of each embedding row. Pass your own question to see its tokens:

```bash
python3 lessons/02-tokens/trace.py
python3 lessons/02-tokens/trace.py "Why is the sky blue?"
```

Then copy `ref/tokenizer.py` somewhere safe, delete the bodies of `chat_prompt` and `embed` (keep
`load_tokenizer`: it is one library call), and write them again from this page. Check with:

```bash
./run 02
```

The checker builds the prompt for four test cases (three chat, one raw text), compares the text and the
ids with what Hugging Face produced, and checks the embedding rows for exact equality.

<details>
<summary>Hints (open only if you're stuck)</summary>

- Each message is `"<|im_start|>" + role + "\n" + content + "<|im_end|>\n"`. Then comes the start of
  the assistant turn, `"<|im_start|>assistant\n"`.
- The empty think block has two newlines inside and two after: `"<think>\n\n</think>\n\n"`.
- If the text differs, the checker prints both versions with `repr`, so a missing `\n` is visible.
- `table[np.array([3, 1, 3])]` returns rows 3, 1 and 3 in that order, shape [3, 1024].

</details>

## 6. Check your understanding

Answer these in your own words. Short answers are fine.

1. `"Paris"` is token 59604 and `" Paris"` is token 12095. Why does the leading space belong to the
   word after it, and why is that the cheaper choice for ordinary text?
2. Why does a byte-level BPE tokenizer never need an "unknown" token? What is the cost for text in
   rarely seen scripts?
3. With thinking off, the prompt ends in `<think>\n\n</think>\n\n`. What would the model most likely
   write first if you left that block out?
4. How many rows of the embedding table can never come from text, and how many bytes do they take in bf16?
5. Interview: the embedding table is 26% of Qwen3-0.6B's weights. What does a large vocabulary buy, and
   what does it cost, for a model this small?
