// Model catalog + library manager: Hugging Face downloads (resumable), OPFS library,
// save to disk, import/open from disk, and Hugging Face search.
import * as storage from './storage.js';

const HF = 'https://huggingface.co';

// Curated: fits in 4 GB wasm32 memory together with its KV cache (f16), and uses a supported
// architecture and quant types. Uncensored ("abliterated") variants are preferred.
// "heavy" models are smarter but several times slower; they need ~2–3.3 GB of browser storage.
export const CATALOG = [
  { file: 'Huihui-Qwen3-4B-abliterated-v2.Q4_K_M.gguf', repo: 'mradermacher/Huihui-Qwen3-4B-abliterated-v2-GGUF', size: 2497277120, name: 'Qwen3 4B', tags: ['uncensored', 'heavy', 'thinking', 'tools'], arch: 'qwen3' },
  { file: 'qwen3-4b-thinking-2507.Q4_K_M.gguf', repo: 'aab20abdullah/qwen_OSINT', size: 2497280256, name: 'Qwen3 4B OSINT', tags: ['osint', 'heavy', 'thinking', 'tools'], arch: 'qwen3' },
  { file: 'Qwen3-8B-abliterated.Q4_K_M.gguf', repo: 'mradermacher/Qwen3-8B-abliterated-GGUF', size: 5027783936, name: 'Qwen3 8B (Q4)', tags: ['uncensored', 'gpu', '16GB+ RAM', 'thinking', 'tools'], arch: 'qwen3' },
  { file: 'Qwen3-14B-abliterated.Q4_K_M.gguf', repo: 'mradermacher/Qwen3-14B-abliterated-GGUF', size: 9001753408, name: 'Qwen3 14B (Q4)', tags: ['uncensored', 'gpu', '24GB+ RAM', 'thinking', 'tools'], arch: 'qwen3' },
  { file: 'webllm:Dans/Qwen2.5-7B-Instruct-abliterated-v3-q4f16_1-MLC', repo: 'Dans/Qwen2.5-7B-Instruct-abliterated-v3-q4f16_1-MLC', libModelId: 'Qwen2.5-7B-Instruct-q4f16_1-MLC', size: 4500000000, name: 'Qwen2.5 7B Abliterated (WebLLM)', tags: ['uncensored', 'webllm', 'webgpu', '16GB+ RAM', 'tools'], arch: 'mlc', webllm: true, rec: true },
  { file: 'webllm:huggingkot/Dolphin3.0-Qwen2.5-3b-q4f16_1-MLC', repo: 'huggingkot/Dolphin3.0-Qwen2.5-3b-q4f16_1-MLC', libModelId: 'Qwen2.5-3B-Instruct-q4f16_1-MLC', size: 1750563535, name: 'Dolphin 3.0 Qwen2.5 3B (WebLLM)', tags: ['uncensored', 'webllm', 'webgpu', 'tools'], arch: 'mlc', webllm: true },
  { file: 'webllm:Hermes-3-Llama-3.1-8B-q4f16_1-MLC', repo: 'Hermes-3-Llama-3.1-8B-q4f16_1-MLC', size: 4530000000, name: 'Hermes 3 Llama 3.1 8B (WebLLM)', tags: ['uncensored', 'webllm', 'webgpu', '16GB+ RAM', 'tools'], arch: 'mlc', webllm: true },
  { file: 'webllm:huggingkot/Dolphin3.0-Llama3.1-8B-q4f16_1-MLC', repo: 'huggingkot/Dolphin3.0-Llama3.1-8B-q4f16_1-MLC', libModelId: 'Llama-3.1-8B-Instruct-q4f16_1-MLC', size: 4530000000, name: 'Dolphin 3.0 Llama 3.1 8B (WebLLM)', tags: ['uncensored', 'webllm', 'webgpu', '16GB+ RAM', 'tools'], arch: 'mlc', webllm: true },
  { file: 'webllm:PPeSse/WhiteRabbitNeo-v2-q4f32-transcoded-MLC', repo: 'PPeSse/WhiteRabbitNeo-v2-q4f32-transcoded-MLC', libModelId: 'Llama-3-8B-Instruct-q4f32_1-MLC', size: 4530000000, name: 'WhiteRabbitNeo v2 8B (WebLLM)', tags: ['cyber', 'uncensored', 'webllm', 'webgpu', '16GB+ RAM', 'tools'], arch: 'mlc', webllm: true },
];

export const MAX_WASM_MODEL_BYTES = 3.35e9; // 4 GiB wasm32 memory minus room for the (f16) KV cache
export const MAX_GPU_MODEL_BYTES = 12e9; // WebGPU streams weights to GPUBuffer outside wasm32 memory
export const MAX_MODEL_BYTES = typeof navigator !== 'undefined' && navigator.gpu ? MAX_GPU_MODEL_BYTES : MAX_WASM_MODEL_BYTES;

export const hfUrl = (repo, file) => `${HF}/${repo}/resolve/main/${encodeURIComponent(file).replace(/%2F/g, '/')}`;

/** Search Hugging Face for GGUF repos. */
export async function hfSearch(query) {
  const q = new URLSearchParams({ search: query, filter: 'gguf', sort: 'downloads', limit: '25' });
  const r = await fetch(`${HF}/api/models?${q}`);
  if (!r.ok) throw new Error(`Hugging Face search failed: HTTP ${r.status}`);
  return (await r.json()).map((m) => ({ repo: m.id, downloads: m.downloads ?? 0 }));
}

/** List .gguf files in a repo (excluding vision projectors). */
export async function hfFiles(repo) {
  const r = await fetch(`${HF}/api/models/${repo}/tree/main?recursive=1`);
  if (!r.ok) throw new Error(`cannot list ${repo}: HTTP ${r.status}`);
  return (await r.json())
    .filter((f) => f.type === 'file' && f.path.endsWith('.gguf') && !/mmproj/i.test(f.path))
    .map((f) => ({ repo, file: f.path, size: f.lfs?.size ?? f.size }))
    .sort((a, b) => a.size - b.size);
}

const META_KEY = 'tn.downloads';

/**
 * Library state machine. Emits 'change' events; state per file:
 * {file, repo, url, size, name, status: 'remote'|'downloading'|'paused'|'retrying'|'error'|'ready', loaded, message, inspect}
 */
export class ModelManager extends EventTarget {
  constructor({ dlWorkerUrl, inspector }) {
    super();
    this.inspector = inspector; // (bytes, total) => Promise<inspect result>  (dependency injected)
    this.items = new Map();
    this.meta = JSON.parse(localStorage.getItem(META_KEY) || '{}');
    this.worker = new Worker(dlWorkerUrl, { type: 'module' });
    this.worker.onmessage = (e) => this.#onWorker(e.data);
    for (const c of CATALOG) this.#upsert({ ...c, url: c.webllm ? '' : hfUrl(c.repo, c.file), status: c.webllm ? 'webllm' : 'remote', loaded: 0, catalog: true });
  }

  #save() {
    localStorage.setItem(META_KEY, JSON.stringify(this.meta));
  }
  #upsert(patch) {
    const cur = this.items.get(patch.file) || {};
    this.items.set(patch.file, { ...cur, ...patch });
    this.dispatchEvent(new Event('change'));
  }
  list() {
    return [...this.items.values()];
  }
  get(file) {
    return this.items.get(file);
  }

  /** Sync with OPFS; resumes interrupted downloads when `autoResume`. */
  async refresh(autoResume) {
    const files = await storage.listFiles();
    const seen = new Set();
    for (const f of files) {
      seen.add(f.name);
      const m = this.meta[f.name] || {};
      const base = this.items.get(f.name) || { file: f.name, name: f.name.replace(/\.gguf$/i, ''), repo: m.repo, url: m.url };
      if (f.partial) {
        const job = ['downloading', 'retrying'].includes(base.status);
        this.#upsert({ ...base, size: m.size || base.size, loaded: f.size, status: job ? base.status : 'paused' });
        if (autoResume && !job && m.url && m.autoresume !== false) this.download(f.name).catch((e) => this.#upsert({ file: f.name, status: "paused", message: e.message }));
      } else {
        this.#upsert({ ...base, size: f.size, loaded: f.size, status: 'ready' });
      }
    }
    for (const it of this.items.values()) {
      if (it.webllm && typeof caches !== 'undefined') {
        try {
          const cache = await caches.open('webllm/config');
          const keys = await cache.keys();
          const hit = keys.some((k) => k.url.includes(it.repo));
          if (hit) this.#upsert({ file: it.file, status: 'ready', loaded: it.size });
          else if (it.status === 'ready') this.#upsert({ file: it.file, status: 'webllm', loaded: 0 });
        } catch {}
        continue;
      }
      if (!seen.has(it.file) && ['ready', 'paused'].includes(it.status)) {
        this.#upsert({ ...it, status: it.catalog || it.url ? 'remote' : 'gone', loaded: 0 });
        if (!it.catalog && !it.url) this.items.delete(it.file);
      }
    }
    this.dispatchEvent(new Event('change'));
  }

  addRemote({ repo, file, size }) {
    const name = file.split('/').pop();
    if (!this.items.has(name)) this.#upsert({ file: name, repo, size, url: hfUrl(repo, file), name: name.replace(/\.gguf$/i, ''), status: 'remote', loaded: 0 });
    return name;
  }

  async download(file) {
    const it = this.items.get(file);
    if (!it?.url && !it?.webllm) throw new Error('no download URL for ' + file);
    if (!it.webllm && it.size > MAX_MODEL_BYTES) throw new Error(`model too large (max ~${(MAX_MODEL_BYTES / 1e9).toFixed(1)} GB${navigator.gpu ? ' with WebGPU' : ' for in-browser WASM'})`);
    const { used, quota } = await storage.usage();
    const need = it.size - (it.loaded || 0);
    if (quota && need > quota - used) {
      throw new Error(`Not enough browser storage: needs ${(need / 1e9).toFixed(2)} GB, ${((quota - used) / 1e9).toFixed(2)} GB free. Delete a model, or download the file yourself and use "Open from disk".`);
    }
    if (it.webllm) {
      navigator.storage.persist?.();
      this.#upsert({ file, status: 'downloading', loaded: 0, message: '' });
      this.worker.postMessage({ type: 'start-webllm', file, modelId: it.repo, libModelId: it.libModelId || null, total: it.size });
      return;
    }
    this.meta[file] = { url: it.url, repo: it.repo, size: it.size, inspected: this.meta[file]?.inspected };
    this.#save();
    navigator.storage.persist?.();
    this.#upsert({ file, status: 'downloading', message: '' });
    this.worker.postMessage({ type: 'start', file, url: it.url, total: it.size, inspected: !!this.meta[file].inspected });
  }

  pause(file) {
    if (this.meta[file]) {
      this.meta[file].autoresume = false;
      this.#save();
    }
    this.worker.postMessage({ type: 'pause', file });
  }

  async remove(file) {
    this.pause(file);
    await new Promise((r) => setTimeout(r, 150));
    const it = this.items.get(file);
    if (it?.webllm) {
      if (typeof caches !== 'undefined') {
        for (const cn of ['webllm/config', 'webllm/wasm', 'webllm/model']) {
          try {
            const cache = await caches.open(cn);
            const keys = await cache.keys();
            await Promise.all(keys.filter((k) => k.url.includes(it.repo)).map((k) => cache.delete(k)));
          } catch {}
        }
      }
      this.#upsert({ file, status: 'webllm', loaded: 0, message: '' });
      return;
    }
    await storage.removeFile(file);
    delete this.meta[file];
    this.#save();
    if (it?.url) this.#upsert({ file, status: 'remote', loaded: 0, message: '' });
    else {
      this.items.delete(file);
      this.dispatchEvent(new Event('change'));
    }
  }

  async #onWorker(m) {
    const it = this.items.get(m.file) || { file: m.file };
    switch (m.type) {
      case 'meta':
        this.#upsert({ file: m.file, size: m.total });
        if (this.meta[m.file]) {
          this.meta[m.file].size = m.total;
          this.#save();
        }
        break;
      case 'progress':
        this.#upsert({ file: m.file, loaded: m.loaded, size: m.total || it.size, status: 'downloading', message: '' });
        break;
      case 'retry':
        this.#upsert({ file: m.file, status: 'retrying', loaded: m.loaded, message: `${m.message} — retry ${m.attempt} in ${Math.round(m.wait / 1000)}s` });
        break;
      case 'paused':
        this.#upsert({ file: m.file, status: 'paused', loaded: m.loaded });
        break;
      case 'error':
        this.#upsert({ file: m.file, status: 'error', message: m.message });
        break;
      case 'done':
        if (this.meta[m.file]) {
          this.meta[m.file].done = true;
          this.#save();
        }
        this.#upsert({ file: m.file, status: 'ready', loaded: m.total, size: m.total, message: '' });
        this.dispatchEvent(new CustomEvent('downloaded', { detail: m.file }));
        break;
      case 'header': {
        // Verify the model will run before downloading the rest.
        let r;
        try {
          r = await this.inspector(m.bytes, m.total);
        } catch (e) {
          r = null;
        }
        if (this.meta[m.file]) {
          this.meta[m.file].inspected = true;
          this.#save();
        }
        if (r) this.#upsert({ file: m.file, inspect: r });
        if (r && r.supported === false) {
          this.pause(m.file);
          this.#upsert({ file: m.file, status: 'error', message: 'Unsupported: ' + (r.problems || []).join('; ') });
        }
        break;
      }
    }
  }

  /** Save a library model to a user-chosen location on disk. */
  async saveToDisk(file) {
    const blob = await storage.openModelFile(file);
    if (window.showSaveFilePicker) {
      const h = await window.showSaveFilePicker({ suggestedName: file, types: [{ description: 'GGUF model', accept: { 'application/octet-stream': ['.gguf'] } }] });
      const w = await h.createWritable();
      await blob.stream().pipeTo(w);
      return h.name;
    }
    const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: file });
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 60000);
    return file;
  }

  /** Import a .gguf File from disk into the library. */
  async importFile(f, onProgress) {
    await storage.importBlob(f, f.name, onProgress);
    await this.refresh(false);
    return f.name;
  }
}
