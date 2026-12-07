// Read a big download piece by piece, without ever holding the whole file in memory.
// The model file is 1.5 GB; the browser keeps a few network chunks at a time plus the GPU copy.
// (On a first load the stream is split for the cache; see fetchCached.)

export class ByteStream {
  constructor(response, onProgress) {
    this.reader = response.body.getReader();
    this.total = Number(response.headers.get("content-length")) || 0;
    this.loaded = 0;
    this.chunk = new Uint8Array(0);
    this.pos = 0;
    this.onProgress = onProgress;
  }

  async _next() {
    const { done, value } = await this.reader.read();
    if (done) throw new Error("The file ended early.");
    this.chunk = value;
    this.pos = 0;
    this.loaded += value.length;
    this.onProgress?.(this.loaded, this.total);
  }

  // Fill `target` (a Uint8Array) with the next target.length bytes.
  async readInto(target) {
    let filled = 0;
    while (filled < target.length) {
      if (this.pos >= this.chunk.length) await this._next();
      const n = Math.min(target.length - filled, this.chunk.length - this.pos);
      target.set(this.chunk.subarray(this.pos, this.pos + n), filled);
      this.pos += n;
      filled += n;
    }
    return target;
  }

  async read(n) {
    return this.readInto(new Uint8Array(n));
  }

  async skip(n) {
    while (n > 0) {
      if (this.pos >= this.chunk.length) await this._next();
      const k = Math.min(n, this.chunk.length - this.pos);
      this.pos += k;
      n -= k;
    }
  }

  // Read and discard whatever is left.
  async drain() {
    this.chunk = new Uint8Array(0);
    this.pos = 0;
    for (;;) {
      const { done, value } = await this.reader.read();
      if (done) return;
      this.loaded += value.length;
      this.onProgress?.(this.loaded, this.total);
    }
  }

  cancel() {
    this.reader.cancel().catch(() => {});
  }
}

// ---- Keeping downloads in the browser ----
//
// The first load of a weights file splits the download in two (ReadableStream.tee): one copy goes
// to the GPU as usual, the other into the browser's Cache Storage. Later loads read the cached copy
// from disk, which takes about a second instead of a 600 MB download. The Cache API only stores a
// response once its whole body has arrived, so an interrupted download leaves nothing behind.

const CACHE_NAME = "qwen3-webgpu-weights-v1";

// expectedBytes (optional): if the cached copy has a different size, it is stale; drop it.
// Returns { response, fromCache, stored }: stored resolves to true once a new copy is saved.
export async function fetchCached(url, { expectedBytes = 0, useCache = true } = {}) {
  const store = useCache && "caches" in globalThis ? await caches.open(CACHE_NAME).catch(() => null) : null;
  if (store) {
    const hit = await store.match(url);
    const size = Number(hit?.headers.get("content-length")) || 0;
    if (hit && (!expectedBytes || size === expectedBytes)) return { response: hit, fromCache: true, stored: Promise.resolve(true) };
    if (hit) await store.delete(url);
  }
  const response = await fetch(url);
  if (!store || !response.ok || !response.body) return { response, fromCache: false, stored: Promise.resolve(false) };
  const [forUs, forCache] = response.body.tee();
  const init = { status: response.status, statusText: response.statusText, headers: response.headers };
  const stored = store.put(url, new Response(forCache, init)).then(
    () => true,
    (e) => { console.warn("Not cached:", e.message); return false; });
  return { response: new Response(forUs, init), fromCache: false, stored };
}

export async function clearCachedWeights() {
  return "caches" in globalThis ? caches.delete(CACHE_NAME) : false;
}

// Total size of everything cached, in bytes (0 if nothing).
export async function cachedBytes() {
  if (!("caches" in globalThis) || !(await caches.has(CACHE_NAME))) return 0;
  const store = await caches.open(CACHE_NAME);
  let total = 0;
  for (const req of await store.keys()) total += Number((await store.match(req))?.headers.get("content-length")) || 0;
  return total;
}
