// Thin host for the Rust/WASM core (raw C ABI, no wasm-bindgen). Runs inside the engine worker.

const enc = new TextEncoder();
const dec = new TextDecoder();

const modules = new Map(); // url -> compiled WebAssembly.Module (compile once, instantiate many)

/** A new core instance with its own, empty shared linear memory. */
export async function instantiateCore(url, { threads = 1 } = {}) {
  if (typeof SharedArrayBuffer === 'undefined') {
    throw new Error('SharedArrayBuffer is unavailable (page must be cross-origin isolated with COOP/COEP headers)');
  }
  if (!modules.has(url)) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`cannot fetch ${url}: HTTP ${res.status}`);
    modules.set(url, await WebAssembly.compile(await res.arrayBuffer()));
  }
  const mod = modules.get(url);
  const memory = new WebAssembly.Memory({ initial: 64, maximum: 65536, shared: true });
  const instance = await WebAssembly.instantiate(mod, { env: { memory, host_now: () => performance.now() } });
  const core = new Core(instance.exports, memory, mod);
  if (threads > 1) await core.initPool(threads);
  return core;
}

export class Core {
  constructor(x, memory, module) {
    this.x = x;
    this.memory = memory;
    this.module = module;
    this.workers = [];
  }
  get mem() {
    return new Uint8Array(this.memory.buffer);
  }
  async initPool(totalThreads) {
    const nw = Math.max(0, totalThreads - 1);
    if (!nw || !this.x.tn_pool_init) return;
    this.x.tn_pool_init(nw);
    const tlsSize = this.x.__tls_size?.value ?? 0;
    const tlsAlign = this.x.__tls_align?.value ?? 16;
    const stackSize = 512 * 1024;
    const workerUrl = new URL('./pool-worker.js', import.meta.url);
    await Promise.all(
      Array.from({ length: nw }, (_, i) => {
        const tid = i + 1;
        const tlsPtr = tlsSize ? (this.x.tn_alloc_aligned(tlsSize, tlsAlign) >>> 0) : 0;
        const stackPtr = (this.x.tn_alloc_aligned(stackSize, 16) >>> 0) + stackSize;
        const w = new Worker(workerUrl, { type: 'module' });
        this.workers.push(w);
        return new Promise((resolve, reject) => {
          w.onmessage = (e) => { if (e.data?.ready === tid) resolve(); };
          w.onerror = (e) => reject(new Error(e.message || 'pool worker error'));
          w.postMessage({ module: this.module, memory: this.memory, tid, tlsPtr, stackPtr });
        });
      })
    );
  }
  terminatePool() {
    for (const w of this.workers) w.terminate();
    this.workers.length = 0;
  }
  #put(s) {
    const b = enc.encode(s);
    const p = this.x.tn_alloc(b.length) >>> 0;
    this.mem.set(b, p);
    return [p, b.length];
  }
  #out(n) {
    const p = this.x.tn_out_ptr() >>> 0;
    return JSON.parse(dec.decode(this.mem.slice(p, p + (n >>> 0))));
  }
  /** Run an engine command with a JSON-serializable argument. */
  cmd(name, arg) {
    const [cp, cl] = this.#put(name);
    const [ap, al] = this.#put(arg === undefined ? '' : JSON.stringify(arg));
    try {
      return this.#out(this.x.tn_cmd(cp, cl, ap, al));
    } finally {
      this.x.tn_free(cp, cl);
      this.x.tn_free(ap, al);
    }
  }
  /** Inspect a GGUF header prefix. */
  inspect(bytes, fileLen) {
    const p = this.x.tn_alloc(bytes.length) >>> 0;
    this.mem.set(bytes, p);
    try {
      return this.#out(this.x.tn_inspect(p, bytes.length, BigInt(fileLen)));
    } finally {
      this.x.tn_free(p, bytes.length);
    }
  }
  /** Extract the text of a PDF (bytes: Uint8Array) → {ok, text, pages} or {ev:'error', message}. */
  pdfText(bytes) {
    const p = this.x.tn_alloc(bytes.length) >>> 0;
    this.mem.set(bytes, p);
    try {
      return this.#out(this.x.tn_pdf_text(p, bytes.length));
    } finally {
      this.x.tn_free(p, bytes.length);
    }
  }
  /** Stream a Blob/File into WASM memory and load it as the active model. */
  async loadModel(blob, ctx, onProgress) {
    if (blob.size > 2_000_000_000 && this.x.tn_model_begin) {
      return this.#loadStaged(blob, ctx, onProgress);
    }
    const ptr = this.x.tn_model_alloc(blob.size) >>> 0;
    if (!ptr) throw new Error(`Not enough memory for a ${(blob.size / 1e9).toFixed(2)} GB model (WASM limit is 4 GB incl. KV cache)`);
    const reader = blob.stream().getReader();
    let off = 0;
    let last = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      new Uint8Array(this.memory.buffer, ptr + off, value.length).set(value);
      off += value.length;
      if (off - last > 16 << 20) {
        last = off;
        onProgress?.(off, blob.size);
      }
    }
    if (off !== blob.size) throw new Error(`model file read incomplete (${off}/${blob.size})`);
    return this.#out(this.x.tn_model_load(ctx));
  }
  async #loadStaged(blob, ctx, onProgress) {
    let staged = null;
    for (let hlen = 32 << 20; hlen <= 256 << 20; hlen *= 2) {
      const head = new Uint8Array(await blob.slice(0, Math.min(blob.size, hlen)).arrayBuffer());
      const p = this.x.tn_alloc(head.length) >>> 0;
      this.mem.set(head, p);
      try {
        staged = this.#out(this.x.tn_model_begin(p, head.length, BigInt(blob.size)));
      } finally {
        this.x.tn_free(p, head.length);
      }
      if (staged.ok || !/truncated|unexpected end/i.test(staged.message || '')) break;
    }
    if (!staged?.ok) throw new Error(staged?.message || 'Not enough memory for model');
    let loaded = 0;
    let last = 0;
    for (const t of staged.tensors) {
      const buf = new Uint8Array(await blob.slice(t.offset, t.offset + t.len).arrayBuffer());
      new Uint8Array(this.memory.buffer, t.ptr >>> 0, t.len).set(buf);
      loaded += t.len;
      if (loaded - last > 16 << 20) {
        last = loaded;
        onProgress?.(loaded, blob.size);
      }
    }
    return this.#out(this.x.tn_model_finish(ctx));
  }
  async loadGpuStage(blob) {
    if (!this.x.tn_model_gpu_begin) return null;
    let meta = null;
    for (let hlen = 4 << 20; hlen <= 256 << 20; hlen *= 2) {
      const head = new Uint8Array(await blob.slice(0, Math.min(blob.size, hlen)).arrayBuffer());
      const p = this.x.tn_alloc(head.length) >>> 0;
      this.mem.set(head, p);
      try {
        meta = this.#out(this.x.tn_model_gpu_begin(p, head.length, BigInt(blob.size)));
      } finally {
        this.x.tn_free(p, head.length);
      }
      if (meta.ok || !/truncated|unexpected end/i.test(meta.message || '')) break;
    }
    return meta;
  }
  async finishGpuStage(blob, smallSpecs, ctx) {
    const bufs = await Promise.all(smallSpecs.map((s) => blob.slice(s.offset, s.offset + s.len).arrayBuffer()));
    const total = bufs.reduce((a, b) => a + b.byteLength, 0);
    const p = this.x.tn_alloc(total) >>> 0;
    let off = 0;
    for (const ab of bufs) {
      this.mem.set(new Uint8Array(ab), p + off);
      off += ab.byteLength;
    }
    try {
      return this.#out(this.x.tn_model_gpu_finish(p, total, ctx));
    } finally {
      this.x.tn_free(p, total);
    }
  }
  unload() {
    this.x.tn_model_unload();
  }
  writeLogits(logits) {
    const p = this.x.tn_gpu_logits_ptr(logits.length) >>> 0;
    new Float32Array(this.memory.buffer, p, logits.length).set(logits);
  }
}
