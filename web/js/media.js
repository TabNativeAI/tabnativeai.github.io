// MediaService: RPC client for media-worker.js (PDF text, image understanding).
export class MediaService {
  #seq = 0;
  #pending = new Map();
  constructor({ workerUrl, wasmUrl }) {
    this.workerUrl = workerUrl;
    this.wasmUrl = wasmUrl;
  }
  #worker() {
    if (!this.worker) {
      this.worker = new Worker(this.workerUrl, { type: 'module' });
      this.worker.onmessage = ({ data: m }) => {
        const p = this.#pending.get(m.id);
        if (m.progress && p?.onProgress) return p.onProgress(m.progress);
        if (!p) return;
        this.#pending.delete(m.id);
        m.error ? p.reject(new Error(m.error)) : p.resolve(m.result);
      };
    }
    return this.worker;
  }
  rpc(msg, onProgress) {
    const id = ++this.#seq;
    return new Promise((resolve, reject) => {
      this.#pending.set(id, { resolve, reject, onProgress });
      this.#worker().postMessage({ ...msg, id, wasmUrl: this.wasmUrl });
    });
  }
  /** Text of a PDF File: { text, pages }. */
  pdfText(file) {
    return this.rpc({ type: 'pdf', file });
  }
  /** Stop all media work immediately (part of the kill switch). */
  kill() {
    this.worker?.terminate();
    this.worker = null;
    for (const [, p] of this.#pending) p.reject(new Error('killed'));
    this.#pending.clear();
  }
}
