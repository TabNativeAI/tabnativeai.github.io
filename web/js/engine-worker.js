// Engine worker: owns the WASM core, loads models, and drives the agent loop step by step,
// yielding between steps so "stop" messages are handled promptly. Terminating this worker
// is the hard kill switch.
import { instantiateCore } from './core.js';
import { GpuRunner } from './gpu.js';
import { openModelFile } from './storage.js';
import { WebllmBackend } from './webllm-backend.js';

let core = null;
let gpu = null;
let webllm = null;
let wasmUrl = null;
let running = false;
let stopReq = false;
const post = (m) => self.postMessage(m);

// zero-delay yield to the event loop
const chan = new MessageChannel();
const waiters = [];
chan.port1.onmessage = () => waiters.shift()?.();
const yieldNow = () => new Promise((r) => { waiters.push(r); chan.port2.postMessage(0); });

const TERMINAL = new Set(['done', 'idle', 'waiting', 'error']);

async function loop() {
  if (running) return;
  running = true;
  stopReq = false;
  try {
    for (;;) {
      if (stopReq) {
        post({ type: 'event', ev: core.cmd('stop') });
        break;
      }
      const t0 = performance.now();
      let ev;
      if (gpu) {
        const req = core.cmd('gpu_step');
        if (req.ev === 'gpu_forward') {
          const logits = await gpu.forward(req.toks, req.pos, req.want_logits);
          if (logits) core.writeLogits(logits);
          ev = core.cmd('gpu_step_done');
        } else {
          ev = req;
        }
      } else {
        ev = core.cmd('step');
      }
      ev.step_ms = performance.now() - t0;
      post({ type: 'event', ev });
      if (TERMINAL.has(ev.ev)) break;
      if (ev.ev === 'tool_calls' && !ev.calls.every((c) => c.blocked)) break; // host must run tools
      if (!gpu || ev.ev !== 'prefill') await yieldNow();
    }
  } catch (e) {
    post({ type: 'crashed', message: String(e?.message || e) });
  } finally {
    running = false;
  }
}

self.onmessage = async ({ data: m }) => {
  try {
    switch (m.type) {
      case 'init':
        wasmUrl = m.wasmUrl;
        core = await instantiateCore(wasmUrl);
        post({ type: 'ready', id: m.id });
        break;
      case 'load': {
        if (m.webllm || m.name?.startsWith('webllm:')) {
          gpu?.destroy();
          gpu = null;
          core?.unload();
          await webllm?.unload();
          webllm = new WebllmBackend((ev) => post({ type: 'event', ev }));
          const onProg = (l, t) => post({ type: 'load-progress', loaded: l, total: t });
          const repo = m.repo || m.name.slice(7);
          const info = await webllm.load(repo, m.ctx, onProg, m.size || 0, m.libModelId || null);
          post({ type: 'loaded', id: m.id, info, name: m.name });
          break;
        }
        await webllm?.unload();
        webllm = null;
        const blob = m.file ?? (await openModelFile(m.name));
        // fresh instance: wasm memory never shrinks, so a previous model would leave a hole
        // that a bigger model plus its KV cache may not fit around
        gpu?.destroy();
        gpu = null;
        core?.terminatePool();
        core = await instantiateCore(wasmUrl, { threads: 1 });
        let info = null;
        const onProg = (l, t) => post({ type: 'load-progress', loaded: l, total: t });
        if (navigator.gpu && core.x.tn_model_gpu_begin) {
          const meta = await core.loadGpuStage(blob);
          if (meta?.ok) {
            try {
              await GpuRunner.openDevice(meta.weights).then((d) => d.destroy());
              info = await core.finishGpuStage(blob, meta.small, m.ctx);
              if (info.ev === 'error') throw new Error(info.message);
              const manifest = core.cmd('gpu_manifest');
              gpu = await GpuRunner.createDirect(manifest, core.mem, meta.weights, blob, onProg);
              info.backend = 'webgpu';
            } catch (e) {
              gpu = null;
              info = null;
              core = await instantiateCore(wasmUrl, { threads: 1 });
              var gpuFallback = String(e?.message || e);
            }
          }
        }
        if (!gpu) {
          info = await core.loadModel(blob, m.ctx, onProg);
          if (info.ev === 'error') throw new Error(info.message);
          if (typeof gpuFallback !== 'undefined') info.gpu_fallback = gpuFallback;
          const threads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
          if (threads > 1) await core.initPool(threads);
          info.backend = threads > 1 ? `wasm-${threads}t` : 'wasm-1t';
        }
        post({ type: 'loaded', id: m.id, info, name: m.name ?? m.file?.name });
        break;
      }
      case 'unload':
        await webllm?.unload();
        webllm = null;
        gpu?.destroy();
        gpu = null;
        core?.unload();
        core?.terminatePool();
        post({ type: 'reply', id: m.id, result: true });
        break;
      case 'inspect':
        post({ type: 'reply', id: m.id, result: core.inspect(new Uint8Array(m.bytes), m.fileLen) });
        break;
      case 'stop':
        if (webllm) post({ type: 'event', ev: webllm.cmd('stop') });
        else if (running) stopReq = true;
        else post({ type: 'event', ev: core.cmd('stop') });
        break;
      case 'cmd': {
        if (webllm && !['selftest', 'native', 'inspect'].includes(m.cmd)) {
          post({ type: 'reply', id: m.id, result: webllm.cmd(m.cmd, m.arg) });
          break;
        }
        const r = core.cmd(m.cmd, m.arg);
        post({ type: 'reply', id: m.id, result: r });
        if (r && (r.ev === 'started' || r.ev === 'resumed')) loop();
        break;
      }
    }
  } catch (e) {
    post({ type: 'error', id: m.id, message: String(e?.message || e) });
  }
};
