// Where the model folders live: Qwen3-0.6B (config, tokenizer, original weights) and the
// Qwen3-0.6B-q8 / -q4 folders made by tools/export_quant.py. Run locally, that's ../models; the
// published pages read them from Hugging Face. Override with ?models=<url>.
// Shared by the explainer page, the tests and the benchmark, so all of them run on the published
// site too, and another machine needs only a browser.

const HOSTED = "https://huggingface.co/Aarxa/qwen3-0.6b-webgpu/resolve/main";
const param = new URLSearchParams(location.search).get("models");
export const MODELS = (param || (location.hostname.endsWith("github.io") ? HOSTED : "../models")).replace(/\/$/, "");
export const BASE = `${MODELS}/Qwen3-0.6B`;
// The hosted copy leaves out the original 16-bit weights (1.5 GB); those stream from Qwen's own repo.
export const BF16_URL = MODELS.startsWith("https://huggingface.co/")
  ? "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/model.safetensors"
  : `${BASE}/model.safetensors`;
// The folder for 8-bit ("q8") or 4-bit ("q4") weights.
export const quantDir = (format) => `${MODELS}/Qwen3-0.6B-${format}`;
