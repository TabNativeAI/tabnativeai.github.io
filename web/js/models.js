// Model catalog + library manager: Hugging Face downloads (resumable), OPFS library,
// save to disk, import/open from disk, and Hugging Face search.
import * as storage from './storage.js';

const HF = 'https://huggingface.co';

// Curated: fits in 4 GB wasm32 memory together with its KV cache (f16), and uses a supported
// architecture and quant types. Uncensored ("abliterated") variants are preferred.
// "heavy" models are smarter but several times slower; they need ~2–3.3 GB of browser storage.
export const CATALOG = [
  { file: 'Qwen2.5-0.5B-Instruct-abliterated.Q8_0.gguf', repo: 'mradermacher/Qwen2.5-0.5B-Instruct-abliterated-GGUF', size: 531068800, name: 'Qwen2.5 0.5B Instruct', tags: ['uncensored', 'fast', 'tools'], arch: 'qwen2', rec: true },
  { file: 'Qwen2.5-0.5B-Instruct-abliterated.Q4_K_M.gguf', repo: 'mradermacher/Qwen2.5-0.5B-Instruct-abliterated-GGUF', size: 397808512, name: 'Qwen2.5 0.5B Instruct (Q4)', tags: ['uncensored', 'smallest'], arch: 'qwen2' },
  { file: 'Huihui-Qwen3-0.6B-abliterated-v2.Q8_0.gguf', repo: 'mradermacher/Huihui-Qwen3-0.6B-abliterated-v2-GGUF', size: 639443552, name: 'Qwen3 0.6B', tags: ['uncensored', 'thinking', 'tools'], arch: 'qwen3' },
  { file: 'Llama-3.2-1B-Instruct-abliterated.Q4_K_M.gguf', repo: 'mradermacher/Llama-3.2-1B-Instruct-abliterated-GGUF', size: 955445792, name: 'Llama 3.2 1B Instruct', tags: ['uncensored'], arch: 'llama' },
  { file: 'Qwen2.5-1.5B-Instruct-abliterated.Q4_K_M.gguf', repo: 'mradermacher/Qwen2.5-1.5B-Instruct-abliterated-GGUF', size: 986049088, name: 'Qwen2.5 1.5B Instruct', tags: ['uncensored', 'best agent', 'tools'], arch: 'qwen2' },
  { file: 'mlabonne_Qwen3-1.7B-abliterated-Q4_K_M.gguf', repo: 'bartowski/mlabonne_Qwen3-1.7B-abliterated-GGUF', size: 1107408832, name: 'Qwen3 1.7B', tags: ['uncensored', 'thinking', 'tools'], arch: 'qwen3' },
  { file: 'Qwen2.5-3B-Instruct-abliterated.Q4_K_M.gguf', repo: 'mradermacher/Qwen2.5-3B-Instruct-abliterated-GGUF', size: 1929903520, name: 'Qwen2.5 3B Instruct', tags: ['uncensored', 'heavy', 'tools'], arch: 'qwen2' },
  { file: 'Llama-3.2-3B-Instruct-abliterated.Q4_K_M.gguf', repo: 'mradermacher/Llama-3.2-3B-Instruct-abliterated-GGUF', size: 2241004512, name: 'Llama 3.2 3B Instruct', tags: ['uncensored', 'heavy'], arch: 'llama' },
  { file: 'Huihui-Qwen3-4B-abliterated-v2.Q4_K_M.gguf', repo: 'mradermacher/Huihui-Qwen3-4B-abliterated-v2-GGUF', size: 2497277120, name: 'Qwen3 4B', tags: ['uncensored', 'heavy', 'thinking', 'tools'], arch: 'qwen3' },
  { file: 'Qwen2.5-7B-Instruct-abliterated-v2.Q2_K.gguf', repo: 'mradermacher/Qwen2.5-7B-Instruct-abliterated-v2-GGUF', size: 3015941120, name: 'Qwen2.5 7B Instruct (Q2)', tags: ['uncensored', 'heavy', 'slow', 'tools'], arch: 'qwen2' },
  { file: 'Meta-Llama-3.1-8B-Instruct-abliterated.Q2_K.gguf', repo: 'mradermacher/Meta-Llama-3.1-8B-Instruct-abliterated-GGUF', size: 3179132096, name: 'Llama 3.1 8B Instruct (Q2)', tags: ['uncensored', 'heavy', 'slow'], arch: 'llama' },
  { file: 'Qwen3-8B-abliterated.Q2_K.gguf', repo: 'mradermacher/Qwen3-8B-abliterated-GGUF', size: 3281732864, name: 'Qwen3 8B (Q2)', tags: ['uncensored', 'heavy', 'slow', 'thinking', 'tools'], arch: 'qwen3' },
  { file: 'Qwen2.5-7B-Instruct-abliterated-v2.Q4_K_M.gguf', repo: 'mradermacher/Qwen2.5-7B-Instruct-abliterated-v2-GGUF', size: 4683074560, name: 'Qwen2.5 7B Instruct (Q4)', tags: ['uncensored', 'gpu', '16GB+ RAM', 'tools'], arch: 'qwen2' },
  { file: 'Meta-Llama-3.1-8B-Instruct-abliterated.Q4_K_M.gguf', repo: 'mradermacher/Meta-Llama-3.1-8B-Instruct-abliterated-GGUF', size: 4920734912, name: 'Llama 3.1 8B Instruct (Q4)', tags: ['uncensored', 'gpu', '16GB+ RAM'], arch: 'llama' },
  { file: 'Qwen3-8B-abliterated.Q4_K_M.gguf', repo: 'mradermacher/Qwen3-8B-abliterated-GGUF', size: 5027783936, name: 'Qwen3 8B (Q4)', tags: ['uncensored', 'gpu', '16GB+ RAM', 'thinking', 'tools'], arch: 'qwen3' },
  { file: 'WhiteRabbitNeo-2.5-Qwen-2.5-Coder-7B-Q4_K_M.gguf', repo: 'bartowski/WhiteRabbitNeo-2.5-Qwen-2.5-Coder-7B-GGUF', size: 4683072032, name: 'WhiteRabbitNeo 2.5 7B (Cyber)', tags: ['cyber', 'gpu', '16GB+ RAM', 'tools'], arch: 'qwen2' },
  { file: 'smollm2-360m-instruct-q8_0.gguf', repo: 'HuggingFaceTB/SmolLM2-360M-Instruct-GGUF', size: 386404992, name: 'SmolLM2 360M Instruct', tags: ['tiny', 'aligned'], arch: 'llama' },
];

export const MAX_WASM_MODEL_BYTES = 3.35e9; // 4 GiB wasm32 memory minus room for the (f16) KV cache
export const MAX_GPU_MODEL_BYTES = 8e9; // WebGPU streams weights to GPUBuffer outside wasm32 memory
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
    for (const c of CATALOG) this.#upsert({ ...c, url: hfUrl(c.repo, c.file), status: 'remote', loaded: 0, catalog: true });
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
    if (!it?.url) throw new Error('no download URL for ' + file);
    if (it.size > MAX_MODEL_BYTES) throw new Error(`model too large (max ~${(MAX_MODEL_BYTES / 1e9).toFixed(1)} GB${navigator.gpu ? ' with WebGPU' : ' for in-browser WASM'})`);
    const { used, quota } = await storage.usage();
    const need = it.size - (it.loaded || 0);
    if (quota && need > quota - used) {
      throw new Error(`Not enough browser storage: needs ${(need / 1e9).toFixed(2)} GB, ${((quota - used) / 1e9).toFixed(2)} GB free. Delete a model, or download the file yourself and use "Open from disk".`);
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
    await storage.removeFile(file);
    delete this.meta[file];
    this.#save();
    const it = this.items.get(file);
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
