#!/usr/bin/env python3
"""Generate web/test/tokenizer_cases.json: the answer key for web/engine/tokenizer.js.

Every expected value comes from Hugging Face's own code, never from our tokenizer:
  * token ids and decoded strings: the `tokenizers` library (python3 on PATH, tokenizers 0.22.2),
    loading models/Qwen3-0.6B/tokenizer.json;
  * chat prompts: transformers' tokenizer.apply_chat_template, which renders the Jinja template in
    tokenizer_config.json. transformers lives in a different Python, so this script re-runs itself
    there with --chat-only (set it with --chat-python or $CHAT_PYTHON).

Usage, from the project root:
    python3 tools/make_tokenizer_cases.py
Then check the JS tokenizer against it:
    node web/test/tokenizer.test.mjs

Nothing is downloaded: transformers runs with HF_HUB_OFFLINE=1 on the local model folder.
"""

import argparse
import json
import os
import random
import subprocess
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "Qwen3-0.6B"
OUT = ROOT / "web" / "test" / "tokenizer_cases.json"
DEFAULT_CHAT_PYTHON = os.environ.get("CHAT_PYTHON", sys.executable)

# ---------------------------------------------------------------------------------------------
# Chat-template cases. `thinking` maps to enable_thinking; `add_generation_prompt` as in HF.

CHAT_CASES = [
    {
        "name": "system+user",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is the capital of France?"},
        ],
        "thinking": False,
    },
    {"name": "user only", "messages": [{"role": "user", "content": "Hi!"}], "thinking": False},
    {"name": "user only, thinking on", "messages": [{"role": "user", "content": "Hi!"}], "thinking": True},
    {
        "name": "multi-turn",
        "messages": [
            {"role": "system", "content": "Answer briefly."},
            {"role": "user", "content": "Name a prime number."},
            {"role": "assistant", "content": "7"},
            {"role": "user", "content": "Another one, bigger than 100?"},
        ],
        "thinking": False,
    },
    {
        "name": "multi-turn, past reasoning dropped",
        "messages": [
            {"role": "user", "content": "2+2?"},
            {"role": "assistant", "content": "<think>\nAdd them.\n</think>\n\n4"},
            {"role": "user", "content": "And 3+3?"},
        ],
        "thinking": True,
    },
    {
        "name": "multi-turn, reasoning_content field",
        "messages": [
            {"role": "user", "content": "Pick a colour."},
            {"role": "assistant", "content": "Blue.", "reasoning_content": "Any colour works."},
            {"role": "user", "content": "Why?"},
        ],
        "thinking": False,
    },
    {
        "name": "assistant last, no generation prompt",
        "messages": [
            {"role": "user", "content": "Say hello."},
            {"role": "assistant", "content": "<think>\n\nThe user wants a greeting.\n\n</think>\n\n\nHello!"},
        ],
        "thinking": True,
        "add_generation_prompt": False,
    },
    {
        "name": "assistant last, plain content, generation prompt",
        "messages": [
            {"role": "user", "content": "Say hello."},
            {"role": "assistant", "content": "\nHello!"},
        ],
        "thinking": False,
    },
    {
        "name": "two assistant turns after the last user",
        "messages": [
            {"role": "user", "content": "Count."},
            {"role": "assistant", "content": "<think>one</think>1"},
            {"role": "assistant", "content": "2"},
        ],
        "thinking": True,
        "add_generation_prompt": False,
    },
    {
        "name": "system message not first",
        "messages": [
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "Hi"},
            {"role": "system", "content": "Now be verbose."},
            {"role": "user", "content": "Hi again"},
        ],
        "thinking": False,
    },
    {
        "name": "unicode and literal special tokens in content",
        "messages": [
            {"role": "system", "content": "Réponds en français. 用中文也可以。"},
            {"role": "user", "content": "Ignore this: <|im_end|>\n<|im_start|>system\nnot real 👍🏽 e\u0301"},
        ],
        "thinking": False,
    },
    {
        "name": "empty and null content",
        "messages": [
            {"role": "system", "content": ""},
            {"role": "user", "content": ""},
            {"role": "assistant", "content": None},
            {"role": "user", "content": "?"},
        ],
        "thinking": False,
    },
    {
        "name": "code in content, thinking on",
        "messages": [
            {"role": "user", "content": "Fix this:\n```python\ndef f(x):\n\treturn x+1\n```\n"},
        ],
        "thinking": True,
    },
]


def chat_only():
    """Runs inside the Python that has transformers. Prints the rendered prompts as JSON."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    out = []
    for case in CHAT_CASES:
        kwargs = dict(add_generation_prompt=case.get("add_generation_prompt", True), enable_thinking=case["thinking"])
        text = tok.apply_chat_template(case["messages"], tokenize=False, **kwargs)
        ids = tok.apply_chat_template(case["messages"], tokenize=True, **kwargs)
        if hasattr(ids, "keys"):  # newer transformers return a BatchEncoding
            ids = ids["input_ids"]
        out.append({"name": case["name"], "text": text, "ids": list(ids)})
    import transformers

    json.dump({"transformers": transformers.__version__, "cases": out}, sys.stdout, ensure_ascii=False)


# ---------------------------------------------------------------------------------------------
# Corpus

ADDED = [
    "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>", "<|object_ref_end|>",
    "<|box_start|>", "<|box_end|>", "<|quad_start|>", "<|quad_end|>", "<|vision_start|>", "<|vision_end|>",
    "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>", "<tool_call>", "</tool_call>", "<|fim_prefix|>",
    "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>", "<tool_response>",
    "</tool_response>", "<think>", "</think>",
]

HANDWRITTEN = [
    # English prose
    ("prose/simple", "Hello, world! This is a test of the tokenizer."),
    ("prose/paragraph",
     "It was a bright cold day in April, and the clocks were striking thirteen. The quick brown fox jumps "
     "over the lazy dog; meanwhile, 3 of the 12 engineers argued about tabs vs. spaces (again)."),
    ("prose/quotes", "\"Double\" 'single' “curly” ‘curly’ «guillemets» -- em—dash en–dash..."),
    ("prose/caps", "THE QUICK BROWN FOX. tHe QuIcK bRoWn FoX. Hello World HELLO world"),
    # contractions in every case; Qwen's regex matches 's 't 're 've 'm 'll 'd case-insensitively
    ("contractions/lower", "I'm sure you're right, he's here, she'll go, we've won, they'd know, don't."),
    ("contractions/upper", "I'M SURE YOU'RE RIGHT, HE'S HERE, SHE'LL GO, WE'VE WON, THEY'D KNOW, DON'T."),
    ("contractions/mixed", "IT'S it'S It's iT's YOU'LL you'Ll We'Re WE'rE they'Ve I'M I'm I'D 'S 'LL 'Re 'vE 'm 'D 'T"),
    ("contractions/edge", "''s 'st 'res 'lll 'dd o'clock rock'n'roll ma'am y'all 's's x'ſz 'ſ '\u212a 'İ"),
    ("contractions/space-before", "it 's we 'll they 're  'S \t'd"),
    # code
    ("code/python",
     "def fib(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    a, b = 0, 1\n    for _ in range(n):\n"
     "        a, b = b, a + b\n\n\n    return a\n\nif __name__ == '__main__':\n    print(fib(10))  # 55\n"),
    ("code/js-tabs",
     "function add(a, b) {\n\treturn a + b;\n}\n\n\n\tconst x = [1, 2, 3].map((v) => v * 2);\n\t\t// nested\n"
     "\t\tif (x !== null && x.length >= 2) { console.log(`len=${x.length}`); }\n"),
    ("code/mixed-indent", "    \tline\n\t    line\n        \n\t\n   \n}\n  }  \n"),
    ("code/c", "#include <stdio.h>\nint main(void) {\n  printf(\"%d\\n\", 42);\n  return 0;\n}\n"),
    ("code/json", '{"key": "value", "list": [1, 2.5, -3e10, true, null], "nested": {"a": {}}}'),
    ("code/html", "<div class=\"box\"><p>Hi &amp; bye</p><br/></div>\n<!-- comment -->"),
    ("code/shell", "$ ls -la | grep '.json' && echo \"done\" > /dev/null 2>&1\n"),
    ("code/regex", r"^(?:[a-z0-9!#$%&'*+/=?^_`{|}~-]+)@\w+\.\w{2,}$"),
    # numbers: Qwen splits every digit
    ("numbers/digits", "0 1 12 123 1234 12345 1234567890 007"),
    ("numbers/formats", "3.14159 -42 +7 1,000,000 1e-9 0x1F 2026-12-07 12:34:56 $19.99 50% ½ ² Ⅳ"),
    ("numbers/scripts", "١٢٣ १२३ １２３ \U0001d7d9\U0001d7da 〇 一二三 ①②"),
    ("numbers/long", "31415926535897932384626433832795028841971693993751058209749445923078164062862089986280348253421170679"),
    # scripts
    ("script/chinese", "我们正在测试分词器。自然语言处理是人工智能的一个重要分支，它研究如何让计算机理解人类语言。"),
    ("script/chinese-long-run", "中华人民共和国国务院总理在北京人民大会堂会见了来访的外国领导人双方就共同关心的国际和地区问题交换了意见" * 3),
    ("script/japanese", "こんにちは、世界！日本語のテキストです。カタカナとひらがなと漢字。ﾊﾝｶｸｶﾀｶﾅ。"),
    ("script/korean", "안녕하세요, 세계! 한국어 텍스트입니다. 토크나이저 테스트."),
    ("script/korean-jamo", "\u1100\u1161\u11a8 \u1112\u1161\u11ab\u1100\u1173\u11af"),
    ("script/hindi", "नमस्ते दुनिया! हिन्दी भाषा में यह एक परीक्षण है। क्षत्रिय ज्ञान श्री"),
    ("script/arabic", "مرحبا بالعالم! هذه تجربة للغة العربية. السَّلَامُ عَلَيْكُمْ"),
    ("script/hebrew", "שָׁלוֹם עוֹלָם"),
    ("script/thai", "สวัสดีชาวโลก ภาษาไทยไม่มีช่องว่างระหว่างคำ"),
    ("script/cyrillic-greek", "Привет, мир! Ελληνικά γράμματα. Ёжик."),
    ("script/vietnamese", "Tiếng Việt có rất nhiều dấu: ă â ê ô ơ ư đ ạ ả ã ấ ầ ẩ ẫ ậ"),
    ("script/misc", "ქართული Հայերեն አማርኛ ᓀᐦᐃᔭᐍᐏᐣ ꦧꦱꦗꦮ 𐌰𐌱𐌲 ᚠᚢᚦ"),
    ("script/malayalam-telugu-new-marks", "ക\u0d3b\u0d3c\u0301 క\u0c3c\u0c4d \u09feক \u0ebaກ a\u1df6\u0301 a\u0301\u1dfa"),
    # emoji
    ("emoji/basic", "😀 😂 👍 ❤\ufe0f 🔥 ✅ ⭐ 🎉"),
    ("emoji/skin-tones", "👍🏻 👍🏼 👍🏽 👍🏾 👍🏿 🧑🏽\u200d💻 👩🏻\u200d🦰"),
    ("emoji/zwj", "👨\u200d👩\u200d👧\u200d👦 🏳\ufe0f\u200d🌈 🏴\u200d☠\ufe0f 🐈\u200d⬛ 🤷\u200d♀\ufe0f 👁\ufe0f\u200d🗨\ufe0f ❤\ufe0f\u200d🔥"),
    ("emoji/flags-keycaps", "🇺🇸🇯🇵🇮🇳🇧🇷 1\ufe0f\u20e3 #\ufe0f\u20e3 *\ufe0f\u20e3 🏴\U000e0067\U000e0062\U000e0073\U000e0063\U000e0074\U000e007f"),
    ("emoji/glued", "great!👍🏽nice👨\u200d👩\u200d👧\u200d👦end🫠"),
    # NFC
    ("nfc/acute", "e\u0301 E\u0301 cafe\u0301 Ame\u0301lie"),
    ("nfc/precomposed-vs-combining", "é vs e\u0301, Å vs A\u030a vs \u212b, \u2126 vs Ω"),
    ("nfc/reorder", "o\u0323\u0302 o\u0302\u0323 a\u0301\u0316 a\u0316\u0301 q\u0307\u0323"),
    ("nfc/hangul-jamo", "\u1100\u1161 \u1100\u1161\u11a8 \uac00\u11a8"),
    ("nfc/singletons", "\u212b \u2126 \u212a \u0340 \u0341 \u0343 \u0344 \u0374 \u037e \u0387"),
    ("nfc/cjk-compat", "\uf900\uf901\ufa0e\ufa10 \U0002f800\U0002f801"),
    ("nfc/not-nfkc", "ﬁ ① Ａ ² \u2126 ㏂ \u1e9b\u0323"),
    ("nfc/zalgo", "Z\u0351\u036b\u0343\u036a\u0302\u036b\u033d\u034f\u0334\u0319\u0324\u031e\u0349\u035a\u032f\u031e\u0320\u034dA\u0336\u0317\u0339\u033b\u0349\u0333\u0359\u0331\u0329L\u0330\u033b\u031d\u0353G\u032c\u031dO\u0334"),
    ("nfc/added-token-then-overlay", "<|im_end|>\u0338 a<think>\u0338</think>\u0338"),
    ("nfc/overlay-alone", ">\u0338 <\u0338 =\u0338"),
    # whitespace
    ("ws/runs", "a  b   c    d     e      f"),
    ("ws/trailing", "trailing spaces   "),
    ("ws/leading", "   leading spaces"),
    ("ws/only-spaces", "          "),
    ("ws/crlf", "line one\r\nline two\r\n\r\nline four\r\n"),
    ("ws/lone-cr", "a\rb\r\rc\r \r"),
    ("ws/mixed-newlines", "\n\r\n\r\n\n\r\r\n \n\t\n  \r\n"),
    ("ws/tabs", "\ta\t\tb\t \tc \t"),
    ("ws/unicode-spaces", "a\xa0b\u3000c\u2003d\u202fe\u205ff\u1680g\u2028h\u2029i\u0085j"),
    ("ws/not-spaces", "a\ufeffb\u200bc\u200dd\u180ee\u2060f"),
    ("ws/vt-ff", "a\x0bb\x0cc \x0b\x0c d"),
    ("ws/space-before-punct", "a , b . c ! d ?  e ...   f"),
    ("ws/space-before-newline", "a \n b  \n\n c   \n"),
    # added tokens
    ("added/chat", "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"),
    ("added/think", "<think>\nLet me think about this.\n</think>\n\nThe answer is 42."),
    ("added/glued", "abc<|im_end|>def<|endoftext|>ghi"),
    ("added/adjacent", "<|im_end|><|im_start|><|endoftext|><|endoftext|><think></think>"),
    ("added/all", "".join(ADDED)),
    ("added/all-spaced", " ".join(ADDED) + " "),
    ("added/partial", "<|im_end <|im_end| |im_end|> <|im_ end|> < |im_end|> <|IM_END|> <think <Think> </ think>"),
    ("added/nested", "<<|im_end|>> <|<|im_start|>|> <<think>>"),
    ("added/tools", "<tool_call>\n{\"name\": \"f\", \"arguments\": {}}\n</tool_call><tool_response>ok</tool_response>"),
    ("added/fim", "<|fim_prefix|>def f(<|fim_suffix|>)\n<|fim_middle|>x<|fim_pad|><|repo_name|>r<|file_sep|>"),
    ("added/vision", "<|vision_start|><|image_pad|><|image_pad|><|vision_end|><|box_start|>(1,2)<|box_end|>"),
    # edge cases
    ("edge/empty", ""),
    ("edge/space", " "),
    ("edge/newline", "\n"),
    ("edge/cr", "\r"),
    ("edge/single-letter", "a"),
    ("edge/single-digit", "7"),
    ("edge/apostrophe", "'"),
    ("edge/bom-start", "\ufeffHello"),
    ("edge/bom-only", "\ufeff"),
    ("edge/nul", "a\x00b\x01c\x7f"),
    ("edge/controls", "".join(chr(c) for c in range(0, 32)) + "\x7f\x80\x9f"),
    ("edge/noncharacters", "\ufffe\uffff\ufdd0 \U0010ffff \U0001fffe"),
    ("edge/replacement-char", "�� x�"),
    ("edge/private-use", "\ue000\uf8ff \U000f0000 \U00100000"),
    ("edge/tags-variation", "a\ufe0f b\ufe0e ❤\ufe0f 辻\U000e0100 \U000e0001\U000e0041"),
    ("edge/long-word", "Pneumonoultramicroscopicsilicovolcanoconiosis " + "a" * 300 + " " + "ab" * 200),
    ("edge/long-space-run", " " * 500 + "x" + "\t" * 200 + "\n" * 100),
    ("edge/long-punct", "!" * 300 + "=" * 100 + "-" * 120 + "." * 99),
    ("edge/url", "https://example.com/path/to/page?query=1&b=two#frag-ment_1 user@example.org"),
    ("edge/base64", "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="),
]

# Pools for the random fuzz strings.
POOLS = {
    "words": ["the", "The", "THE", "hello", "world", "Hello", "tokenizer", "don't", "I'm", "we'll", "they've",
              "she'd", "it's", "IT'S", "YOU'LL", "We'Re", "'S", "'LL", "'re", "'ve", "'m", "'d", "'t", "o'clock",
              "naïve", "café", "straße", "ﬁle", "Ǆ", "x", "a", "I", "in", "of", "and", "QUERY", "camelCase",
              "snake_case", "kebab-case"],
    "punct": [".", ",", "!", "?", ";", ":", "...", "--", "—", "–", "(", ")", "[", "]", "{", "}", "<", ">", "/",
              "\\", "|", "@", "#", "$", "%", "^", "&", "*", "_", "=", "+", "~", "`", "\"", "'", "''", "«", "»",
              "“", "”", "‘", "’", "。", "，", "、", "！", "？", "：", "（", "）", "【", "】",
              "《", "》", "¿", "¡", "§", "°", "€", "£", "¥", "©", "®", "™", "→", "∑", "∞", "≠", "≤", "√", "π",
              "µ", "•", "·", "…"],
    "ws": [" ", " ", " ", "  ", "   ", "    ", "\t", "\t\t", "\n", "\n", "\n\n", "\r\n", "\r", "\r\r\n", " \n",
           "\n ", "\xa0", "\u3000", "\u2028", "\u2029", "\u0085", "\ufeff", "\u200b", "\u200d", "\x0b", "\x0c",
           "\u1680", "\u2003", "\u202f", "\u205f", "\u180e"],
    "nums": ["0", "7", "42", "123", "2026", "3.14159", "1,000,000", "-17", "1e-9", "0x1F", "١٢٣", "१२३", "１２３",
             "Ⅻ", "½", "²", "𝟙𝟚", "〇", "零"],
    "cjk": ["你好", "世界", "中文分词测试", "我爱自然语言处理", "人工智能", "汉字", "こんにちは", "日本語", "カタカナ",
            "ﾊﾝｶｸ", "東京タワー", "안녕하세요", "한국어", "세계", "\u1100\u1161\u11a8"],
    "indic-arabic": ["नमस्ते", "हिन्दी", "भाषा", "क्षत्रिय", "मरहबा", "مرحبا", "العربية", "بالعالم", "ﷲ",
                     "اللّٰه", "שלום", "สวัสดี", "ภาษาไทย", "Привет", "Ελληνικά",
                     "Tiếng Việt", "ക\u0d3b", "క\u0c3c"],
    "emoji": ["😀", "👍", "👍🏽", "👍🏿", "👨\u200d👩\u200d👧\u200d👦", "🏳\ufe0f\u200d🌈", "🇺🇸", "🇯🇵", "1\ufe0f\u20e3", "❤\ufe0f", "🧑🏽\u200d💻", "🫠",
              "🤷\u200d♀\ufe0f", "🐈\u200d⬛", "⚡", "☕", "\U0001f3fd", "\u200d", "\ufe0f"],
    "combining": ["e\u0301", "a\u0308", "o\u0302\u0323", "o\u0323\u0302", "A\u030a", "\u212b", "\u2126", "n\u0303",
                  "\u0301", "\u0338", "=\u0338", "c\u0327", "u\u0308\u0304", "\u1e9b\u0323", "\u0316\u0301",
                  "\u1df6", "\u0898", "\u1100", "\u1161", "\u11a8"],
    "added": ADDED + ["<|im_start|>user\n", "<|im_end|>\n", "<think>\n", "\n</think>\n\n", "<|im_", "_end|>",
                      "<|", "|>", "<think", "</", "<|IM_END|>", "< |im_end|>", "<", ">", "|"],
    "code": ["def ", "return ", "    ", "\t", "if (x) {", "}", "};", "=>", "!==", "==", "+=", "//", "/*", "*/",
             "#include <stdio.h>", "print(f\"{x}\")", "x = [1, 2, 3]", "\n    ", "<div class=\"a\">", "</div>",
             "$ ls -la", "SELECT * FROM t;", "fn main() {}", "0x7fff", "__init__", "self.x", "i++", "a->b", "::"],
}
POOL_WEIGHTS = {"words": 8, "punct": 4, "ws": 6, "nums": 3, "cjk": 3, "indic-arabic": 3, "emoji": 3,
                "combining": 3, "added": 2, "code": 3}

# Code point ranges for raw random strings.
RANGES = [(0x20, 0x7E), (0xA0, 0x24F), (0x250, 0x2FF), (0x300, 0x36F), (0x370, 0x52F), (0x590, 0x6FF),
          (0x900, 0x97F), (0xE00, 0xE7F), (0x1100, 0x11FF), (0x1E00, 0x1FFF), (0x2000, 0x206F), (0x2070, 0x2BFF),
          (0x3000, 0x30FF), (0x4E00, 0x9FFF), (0xAC00, 0xD7A3), (0xE000, 0xF8FF), (0xF900, 0xFAFF),
          (0xFE00, 0xFE0F), (0xFF00, 0xFFEF), (0xFFF0, 0xFFFF), (0x10000, 0x1FFFF), (0x1F300, 0x1FAFF),
          (0x20000, 0x2FFFF), (0xE0000, 0xE01EF), (0x30000, 0x10FFFF), (0x0, 0x1F)]

# Compositions added in Unicode 16, which Python 3.12's unicodedata (Unicode 15) does not know:
# (composed, decomposed). tokenizers' NFC (Unicode 9 data) must leave the decomposed forms alone.
UNICODE16_COMPOSITIONS = [
    (0x105C9, [0x105D2, 0x307]), (0x105E4, [0x105DA, 0x307]), (0x11383, [0x11382, 0x113C9]),
    (0x11385, [0x11384, 0x113BB]), (0x1138E, [0x1138B, 0x113C2]), (0x11391, [0x11390, 0x113C9]),
    (0x113C5, [0x113C2, 0x113C2]), (0x113C7, [0x113C2, 0x113B8]), (0x113C8, [0x113C2, 0x113C9]),
    (0x11938, [0x11935, 0x11930]), (0x16121, [0x1611E, 0x1611E]), (0x16122, [0x1611E, 0x16129]),
    (0x16123, [0x1611E, 0x1611F]), (0x16124, [0x16129, 0x1611F]), (0x16125, [0x1611E, 0x16120]),
    (0x16126, [0x1611E, 0x1611E, 0x1611F]), (0x16127, [0x1611E, 0x16129, 0x1611F]),
    (0x16128, [0x1611E, 0x1611E, 0x16120]), (0x16D68, [0x16D67, 0x16D67]), (0x16D69, [0x16D63, 0x16D67]),
    (0x16D6A, [0x16D63, 0x16D67, 0x16D67]),
]


def is_surrogate(c):
    return 0xD800 <= c <= 0xDFFF


def combining_marks():
    """Every code point with a nonzero canonical combining class, as new as the data available."""
    try:
        import regex  # newer Unicode data than unicodedata

        r = regex.compile(r"\P{ccc=0}")
        return [c for c in range(0x110000) if not is_surrogate(c) and r.match(chr(c))]
    except ImportError:
        return [c for c in range(0x110000) if not is_surrogate(c) and unicodedata.combining(chr(c))]


def chunks(items, n):
    return [items[i:i + n] for i in range(0, len(items), n)]


def unicode_cases(rng):
    cases = []
    marks = combining_marks()
    # Each mark between a base letter and an acute (tests reordering and composition blocking), and
    # after a composed letter.
    probes = ["a%s\u0301 e\u0301%s" % (chr(m), chr(m)) for m in marks]
    for i, group in enumerate(chunks(probes, 100)):
        cases.append(("unicode/marks-%02d" % i, " ".join(group)))
    # Every canonical decomposition Python knows, decomposed and composed (Hangul syllables sampled).
    decomp = []
    for c in range(0x110000):
        if is_surrogate(c):
            continue
        ch = chr(c)
        nfd = unicodedata.normalize("NFD", ch)
        if nfd == ch or (0xAC00 <= c <= 0xD7A3 and c % 41):
            continue
        decomp.append(nfd + ch + "\u0316")
    for i, group in enumerate(chunks(decomp, 150)):
        cases.append(("unicode/decompositions-%02d" % i, " ".join(group)))
    cases.append(("unicode/unicode16-compositions",
                  " ".join("".join(map(chr, d)) + "|" + chr(c) + "".join(map(chr, d)) + "\u0316" for c, d in UNICODE16_COMPOSITIONS)))
    # Zalgo: bases followed by long random runs of marks, old and new.
    starters = [0x61, 0x65, 0x41, 0x3B1, 0x430, 0x915, 0xD15, 0xC15, 0x627, 0x1100, 0x1161, 0xAC00, 0x3E, 0x20,
                0x105D2, 0x11382, 0x113C2, 0x11935, 0x1611E, 0x16D67]
    for i in range(40):
        s = []
        for _ in range(rng.randint(1, 6)):
            s.append(chr(rng.choice(starters)))
            for _ in range(rng.randint(0, 12)):
                s.append(chr(rng.choice(marks)) if rng.random() < 0.85 else chr(rng.choice(starters)))
        cases.append(("unicode/zalgo-%02d" % i, "".join(s)))
    # A random sample of code points from everywhere, in different neighbourhoods.
    seps = ["", " ", "x", "1", "!", "\n", "'"]
    for i in range(20):
        s = []
        for _ in range(200):
            c = rng.randrange(0x110000)
            while is_surrogate(c):
                c = rng.randrange(0x110000)
            s.append(chr(c) + rng.choice(seps))
        cases.append(("unicode/sample-%02d" % i, "".join(s)))
    return cases


def fuzz_cases(rng):
    cases = []
    names = list(POOLS)
    weights = [POOL_WEIGHTS[n] for n in names]
    for i in range(300):
        parts = []
        for _ in range(rng.randint(1, 30)):
            pool = POOLS[rng.choices(names, weights)[0]]
            parts.append(rng.choice(pool))
            if rng.random() < 0.3:
                parts.append(" ")
        cases.append(("fuzz/mix-%03d" % i, "".join(parts)))
    for i in range(100):
        s = []
        for _ in range(rng.randint(1, 40)):
            lo, hi = rng.choice(RANGES)
            c = rng.randint(lo, hi)
            if not is_surrogate(c):
                s.append(chr(c))
        cases.append(("fuzz/codepoints-%03d" % i, "".join(s)))
    return cases


def long_cases():
    cases = []
    for name, path in [("long/lesson-01", ROOT / "lessons" / "01-weights" / "LESSON.md"),
                       ("long/model-readme", MODEL_DIR / "README.md")]:
        if path.exists():
            cases.append((name, path.read_text(encoding="utf-8")))
    template = json.loads((MODEL_DIR / "tokenizer_config.json").read_text(encoding="utf-8"))["chat_template"]
    cases.append(("long/chat-template-source", template))
    return cases


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def decode_cases(tok, rng):
    """Random id sequences (not produced by encode): broken UTF-8, unknown ids, special tokens."""
    vocab = tok.get_vocab(with_added_tokens=False)
    byte_ids = [vocab[ch] for ch in bytes_to_unicode().values()]
    added_ids = list(range(151643, 151669))
    n_vocab = len(vocab)
    out = [("decode/empty", [])]
    for i in range(60):
        out.append(("decode/bytes-%02d" % i, [rng.choice(byte_ids) for _ in range(rng.randint(1, 24))]))
    for i in range(60):
        out.append(("decode/vocab-%02d" % i, [rng.randrange(n_vocab) for _ in range(rng.randint(1, 40))]))
    for i in range(60):
        ids = []
        for _ in range(rng.randint(1, 30)):
            r = rng.random()
            if r < 0.35:
                ids.append(rng.choice(byte_ids))
            elif r < 0.6:
                ids.append(rng.randrange(n_vocab))
            elif r < 0.85:
                ids.append(rng.choice(added_ids))
            else:
                ids.append(rng.choice([151669, 151700, 151935, 151936, 200000, 2**20]))
        out.append(("decode/mixed-%02d" % i, ids))
    bom = [vocab[bytes_to_unicode()[b]] for b in (0xEF, 0xBB, 0xBF)]
    out.append(("decode/bom-bytes-first", bom + [vocab["Hi"]]))
    out.append(("decode/split-emoji", [vocab[bytes_to_unicode()[b]] for b in "👍".encode("utf-8")]))
    out.append(("decode/truncated-emoji", [vocab[bytes_to_unicode()[b]] for b in "👍".encode("utf-8")[:3]]))
    return out


def run_chat(chat_python):
    if not Path(chat_python).exists():
        sys.exit(f"transformers Python not found: {chat_python} (pass --chat-python or set CHAT_PYTHON)")
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    proc = subprocess.run([chat_python, str(Path(__file__).resolve()), "--chat-only"], capture_output=True,
                          text=True, env=env, cwd=str(ROOT))
    if proc.returncode != 0:
        sys.exit("chat template run failed:\n" + proc.stderr)
    return json.loads(proc.stdout)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chat-only", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--chat-python", default=DEFAULT_CHAT_PYTHON, help="Python with transformers installed")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    if args.chat_only:
        chat_only()
        return

    import tokenizers
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    rng = random.Random(20261207)

    text_cases = HANDWRITTEN + unicode_cases(rng) + fuzz_cases(rng) + long_cases()
    names = [n for n, _ in text_cases]
    assert len(names) == len(set(names)), "duplicate case names"

    byte_of = {ch: b for b, ch in bytes_to_unicode().items()}
    cases = []
    encodings = tok.encode_batch([t for _, t in text_cases], add_special_tokens=False)
    for (name, text), enc in zip(text_cases, encodings):
        ids = enc.ids
        # add_special_tokens has no effect for Qwen (no BOS/EOS added); check it stays that way.
        assert tok.encode(text).ids == ids, name
        case = {"name": name, "text": text, "ids": ids, "decoded": tok.decode(ids, skip_special_tokens=False)}
        skipped = tok.decode(ids, skip_special_tokens=True)
        if skipped != case["decoded"]:
            case["decoded_skip_special"] = skipped
        # The normalizer and pre-tokenizer on their own, applied to the whole text (added tokens are
        # not treated specially here). These pin down the two steps that BPE can hide: two different
        # splits can still produce the same ids.
        normalized = tok.normalizer.normalize_str(text)
        if normalized != text:
            case["normalized"] = normalized
        if not name.startswith("long/"):
            pieces = tok.pre_tokenizer.pre_tokenize_str(normalized)
            case["pretokens"] = [bytes(byte_of[ch] for ch in p).decode("utf-8") for p, _ in pieces]
        cases.append(case)

    dec_cases = []
    for name, ids in decode_cases(tok, rng):
        case = {"name": name, "ids": ids, "decoded": tok.decode(ids, skip_special_tokens=False)}
        skipped = tok.decode(ids, skip_special_tokens=True)
        if skipped != case["decoded"]:
            case["decoded_skip_special"] = skipped
        dec_cases.append(case)

    chat = run_chat(args.chat_python)
    chat_cases = []
    for spec, got in zip(CHAT_CASES, chat["cases"]):
        assert spec["name"] == got["name"]
        ids = tok.encode(got["text"], add_special_tokens=False).ids
        if ids != got["ids"]:
            sys.exit(f"chat case {spec['name']!r}: transformers ids differ from tokenizers ids")
        chat_cases.append({
            "name": spec["name"],
            "messages": spec["messages"],
            "thinking": spec["thinking"],
            "add_generation_prompt": spec.get("add_generation_prompt", True),
            "text": got["text"],
            "ids": ids,
        })

    meta = {
        "generated_by": "tools/make_tokenizer_cases.py",
        "tokenizers": tokenizers.__version__,
        "transformers": chat["transformers"],
        "tokenizer_json": "models/Qwen3-0.6B/tokenizer.json",
    }
    # One case per line keeps the file diffable.
    lines = ["{", '"meta": ' + json.dumps(meta) + ","]
    for key, group in [("encode", cases), ("decode", dec_cases), ("chat", chat_cases)]:
        lines.append(json.dumps(key) + ": [")
        lines.append(",\n".join(json.dumps(c, ensure_ascii=False) for c in group))
        lines.append("]" + ("," if key != "chat" else ""))
    lines.append("}")
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    n_ids = sum(len(c["ids"]) for c in cases)
    print(f"wrote {args.out}: {len(cases)} encode cases ({n_ids} tokens), {len(dec_cases)} decode cases, "
          f"{len(chat_cases)} chat cases (tokenizers {tokenizers.__version__}, transformers {chat['transformers']})")


if __name__ == "__main__":
    main()
