"""Lesson 02: text to token ids, and ids to vectors.

The Python reference uses the Hugging Face `tokenizers` library. The browser engine has its own
tokenizer written from scratch (web/engine/tokenizer.js), and this library is what it's tested against.
"""

from pathlib import Path

from tokenizers import Tokenizer

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "Qwen3-0.6B"


def load_tokenizer(model_dir=MODEL_DIR):
    return Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))


def chat_prompt(messages, thinking=False):
    """Qwen3's chat format for plain messages. The model was trained on text laid out like this:

        <|im_start|>user
        What is 2+2?<|im_end|>
        <|im_start|>assistant
        <think>

        </think>

    The empty <think> block switches off Qwen3's step-by-step "thinking" mode, so it answers directly.
    """
    text = ""
    for m in messages:
        text += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
    text += "<|im_start|>assistant\n"
    if not thinking:
        text += "<think>\n\n</think>\n\n"
    return text


def embed(token_ids, embedding_table):
    """An embedding is a row lookup: token 42 becomes row 42 of the table."""
    return embedding_table[token_ids]
