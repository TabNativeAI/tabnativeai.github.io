// Resumable downloader. Writes straight to OPFS with sync access handles (durable across
// tab reloads/crashes), continues with HTTP Range requests, retries with backoff.
import { modelsDir } from './storage.js';
import { getWebllm, prepareWebllmConfig } from './webllm-backend.js';

const jobs = new Map(); // file -> AbortController
const post = (m) => self.postMessage(m);
const sleep = (ms, signal) =>
  new Promise((r) => {
    const t = setTimeout(r, ms);
    signal?.addEventListener('abort', () => { clearTimeout(t); r(); }, { once: true });
  });
const HEADER_BYTES = 16 << 20;

self.onmessage = ({ data: m }) => {
  if (m.type === 'start' && !jobs.has(m.file)) run(m);
  if (m.type === 'start-webllm' && !jobs.has(m.file)) runWebllm(m);
  if (m.type === 'pause') jobs.get(m.file)?.abort();
};

async function run({ file, url, total, inspected }) {
  const ctrl = new AbortController();
  jobs.set(file, ctrl);
  let h;
  try {
    const dir = await modelsDir();
    const fh = await dir.getFileHandle(file + '.part', { create: true });
    h = await fh.createSyncAccessHandle();
    let off = h.getSize();
    let attempt = 0;
    let sentHeader = inspected;
    const maybeHeader = (force) => {
      if (sentHeader || (!force && off < HEADER_BYTES)) return;
      sentHeader = true;
      const n = Math.min(off, HEADER_BYTES);
      const buf = new Uint8Array(n);
      h.read(buf, { at: 0 });
      post({ type: 'header', file, bytes: buf.buffer, total }, [buf.buffer]);
    };
    for (;;) {
      try {
        if (total && off >= total) break;
        const res = await fetch(url, { headers: off > 0 ? { Range: `bytes=${off}-` } : {}, signal: ctrl.signal });
        if (off > 0 && res.status === 200) {
          h.truncate(0); // server ignored the range: restart cleanly
          off = 0;
        } else if (!res.ok) {
          const e = new Error(`HTTP ${res.status}`);
          e.fatal = res.status === 404 || res.status === 401 || res.status === 403;
          throw e;
        }
        const cr = res.headers.get('content-range');
        const t = cr ? +cr.split('/')[1] : off + +(res.headers.get('content-length') || 0);
        if (t && total && t !== total) {
          h.truncate(0); // file changed upstream
          off = 0;
          total = t;
          continue;
        }
        total = t || total;
        post({ type: 'meta', file, total });
        const reader = res.body.getReader();
        let lastFlush = off;
        let lastPost = 0;
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          h.write(value, { at: off });
          off += value.length;
          attempt = 0;
          if (off - lastFlush > 8 << 20) {
            h.flush();
            lastFlush = off;
          }
          const now = performance.now();
          if (now - lastPost > 300) {
            lastPost = now;
            post({ type: 'progress', file, loaded: off, total });
          }
          maybeHeader(false);
        }
        h.flush();
        if (total && off < total) throw new Error('connection closed early');
        break;
      } catch (e) {
        if (ctrl.signal.aborted) {
          h.flush();
          post({ type: 'paused', file, loaded: off, total });
          return;
        }
        if (e.fatal || ++attempt > 10) {
          post({ type: 'error', file, message: String(e.message || e), loaded: off, total });
          return;
        }
        const wait = Math.min(30000, 1000 * 2 ** attempt);
        post({ type: 'retry', file, message: String(e.message || e), wait, attempt, loaded: off, total });
        await sleep(wait, ctrl.signal);
        if (ctrl.signal.aborted) {
          post({ type: 'paused', file, loaded: off, total });
          return;
        }
      }
    }
    maybeHeader(true);
    h.close();
    h = null;
    await fh.move(file);
    post({ type: 'done', file, total });
  } catch (e) {
    post({ type: 'error', file, message: String(e.message || e) });
  } finally {
    try {
      h?.close();
    } catch {}
    jobs.delete(file);
  }
}

async function runWebllm({ file, modelId, libModelId, total }) {
  const ctrl = new AbortController();
  jobs.set(file, ctrl);
  let loaded = 0;
  try {
    const { CreateMLCEngine } = await getWebllm();
    const appConfig = await prepareWebllmConfig(modelId, libModelId);
    const engine = await CreateMLCEngine(modelId, {
      appConfig,
      initProgressCallback: (r) => {
        if (total <= 0) return;
        let frac = typeof r.progress === 'number' ? r.progress : 0;
        if (frac === 0 && typeof r.text === 'string') {
          const m = r.text.match(/\[(\d+)\/(\d+)\]/);
          if (m && +m[2] > 0) frac = +m[1] / +m[2];
        }
        loaded = Math.round(frac * total);
        post({ type: 'progress', file, loaded, total });
      },
      logLevel: 'ERROR',
    });
    await engine.unload();
    post({ type: 'done', file, total });
  } catch (e) {
    if (ctrl.signal.aborted) post({ type: 'paused', file, loaded });
    else post({ type: 'error', file, message: String(e?.message || e) });
  } finally {
    jobs.delete(file);
  }
}
