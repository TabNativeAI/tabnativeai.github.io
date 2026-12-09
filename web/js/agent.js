// AgentController: bridges the engine worker and the tool registry.
// - runs requested tools according to per-tool policy (auto / ask / off is enforced in Rust)
// - Stop  = soft stop (finish current step, keep model loaded)
// - Kill  = hard stop (terminate the worker immediately, abort tools; model must be reloaded)
// Emits 'state' and 'log' events (CustomEvent.detail) for the UI and the debug log.

const TOOL_TIMEOUT_MS = 60000;

export class AgentController extends EventTarget {
  constructor({ workerUrl, wasmUrl, tools, getConfig, onIdle }) {
    super();
    Object.assign(this, { workerUrl, wasmUrl, tools, getConfig, onIdle });
    this.state = 'starting';
    this.model = null; // {name, info}
    this.lastSource = null;
    this.seq = 0;
    this.pending = new Map();
    this.approvals = new Map();
    this.toolAbort = null;
    this.stats = {};
  }

  #emit(type, detail) {
    this.dispatchEvent(new CustomEvent(type, { detail }));
  }
  log(kind, data) {
    this.#emit('log', { t: Date.now(), kind, ...data });
  }
  #set(state) {
    if (this.state === state) return;
    this.state = state;
    this.#emit('state', { state });
    if (state === 'idle') this.onIdle?.();
  }

  async spawn() {
    this.worker?.terminate();
    this.worker = new Worker(this.workerUrl, { type: 'module' });
    this.worker.onmessage = (e) => this.#onMessage(e.data);
    this.worker.onerror = (e) => this.log('error', { message: 'worker error: ' + (e.message || e) });
    await this.#rpc({ type: 'init', wasmUrl: this.wasmUrl });
    this.#set(this.model ? 'idle' : 'nomodel');
  }

  #rpc(msg) {
    const id = ++this.seq;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ ...msg, id });
    });
  }
  cmd(cmd, arg) {
    return this.#rpc({ type: 'cmd', cmd, arg });
  }

  #onMessage(m) {
    const p = m.id && this.pending.get(m.id);
    if (p && ['ready', 'reply', 'loaded', 'error'].includes(m.type)) {
      this.pending.delete(m.id);
      m.type === 'error' ? p.reject(new Error(m.message)) : p.resolve(m.type === 'reply' ? m.result : m);
      if (m.type !== 'error') return;
    }
    switch (m.type) {
      case 'load-progress':
        this.#emit('load', { loaded: m.loaded, total: m.total });
        break;
      case 'event':
        this.#onEngine(m.ev);
        break;
      case 'crashed':
        this.log('error', { message: 'engine crashed: ' + m.message + ' — reload the model' });
        this.model = null;
        this.spawn();
        break;
      case 'error':
        this.log('error', { message: m.message });
        break;
    }
  }

  // ---------------- model ----------------

  /** source: {name} (library) or {file} (File from disk). */
  async load(source, ctx) {
    if (this.state === 'loading') throw new Error('another model is already loading');
    if (['thinking', 'acting', 'awaiting'].includes(this.state)) this.kill();
    this.#set('loading');
    this.lastSource = source;
    const t0 = performance.now();
    try {
      const r = await this.#rpc({ type: 'load', ...source, ctx });
      this.model = { name: r.name, info: r.info };
      this.log('model', { message: `loaded ${r.name} [${r.info.backend || 'wasm'}${r.info.gpu_fallback ? ': ' + r.info.gpu_fallback : ''}] in ${((performance.now() - t0) / 1000).toFixed(1)}s`, info: r.info });
      this.#set('idle');
      return r.info;
    } catch (e) {
      this.model = null;
      this.#set('nomodel');
      this.log('error', { message: 'load failed: ' + e.message });
      throw e;
    }
  }

  async unload() {
    if (this.state !== 'idle' && this.state !== 'nomodel') {
      this.kill();
      this.#set('nomodel');
      this.log('model', { message: 'model unloaded' });
      return;
    }
    await this.#rpc({ type: 'unload' });
    this.model = null;
    this.#set('nomodel');
    this.log('model', { message: 'model unloaded' });
  }

  inspect(bytes, fileLen) {
    return this.#rpc({ type: 'inspect', bytes, fileLen });
  }
  native(name, args) {
    return this.cmd('native_tool', { name, args });
  }

  // ---------------- agent ----------------

  async send(text) {
    if (!this.model) throw new Error('load a model first');
    const cfg = this.getConfig();
    await this.cmd('configure', cfg);
    this.log('user', { text });
    const r = await this.cmd('user', text);
    if (r.ev === 'error') throw new Error(r.message);
    this.#set('thinking');
  }

  /** Soft stop: the engine finishes the current step and keeps the partial answer. */
  stop() {
    this.log('control', { message: 'stop requested' });
    this.toolAbort?.abort();
    for (const [, a] of this.approvals) a(false);
    this.approvals.clear();
    this.worker?.postMessage({ type: 'stop' });
  }

  /** Hard kill: terminates the engine worker immediately. */
  kill() {
    this.log('control', { message: 'KILL — engine terminated' });
    this.toolAbort?.abort();
    this.approvals.clear();
    this.worker?.terminate();
    for (const [, p] of this.pending) p.reject(new Error('killed'));
    this.pending.clear();
    this.model = null;
    this.#set('killed');
    this.#emit('killed', {});
    this.spawn().catch((e) => this.log('error', { message: e.message }));
  }

  approve(id, yes) {
    const a = this.approvals.get(id);
    if (a) {
      this.approvals.delete(id);
      a(yes);
    }
  }

  async #onEngine(ev) {
    this.#emit('engine', ev);
    switch (ev.ev) {
      case 'prefill':
        if (ev.done === ev.total) this.log('prefill', { message: `prompt ${ev.total} tokens processed in ${(ev.ms / 1000).toFixed(1)}s` });
        break;
      case 'done':
        this.stats = ev.stats || this.stats;
        this.log('done', { message: `finished (${ev.reason})`, stats: ev.stats });
        this.#set('idle');
        break;
      case 'tool_calls':
        this.stats = ev.stats || this.stats;
        await this.#runTools(ev);
        break;
      case 'error':
        this.log('error', { message: ev.message });
        this.#set('idle');
        break;
    }
  }

  async #runTools(ev) {
    this.#set('acting');
    for (const c of ev.calls) {
      if (c.blocked) {
        this.log('tool', { id: c.id, name: c.name, args: c.args, status: 'blocked', result: c.blocked });
        continue;
      }
      if (c.needs_approval) {
        this.#set('awaiting');
        this.log('tool', { id: c.id, name: c.name, args: c.args, status: 'awaiting' });
        const ok = await new Promise((res) => this.approvals.set(c.id, res));
        if (this.state === 'killed') return;
        if (!ok) {
          this.log('tool', { id: c.id, name: c.name, args: c.args, status: 'denied', result: 'denied by user' });
          await this.#result(c.id, false, 'The user denied this action.');
          continue;
        }
        this.#set('acting');
      }
      this.log('tool', { id: c.id, name: c.name, args: c.args, status: 'running', step: ev.step, max: ev.max_steps });
      const t0 = performance.now();
      this.toolAbort = new AbortController();
      const ctl = this.toolAbort;
      let ok = true;
      let result;
      try {
        result = await Promise.race([
          this.tools.run(c.name, c.args, { signal: ctl.signal }),
          new Promise((_, rej) => {
            setTimeout(() => rej(new Error('tool timed out')), TOOL_TIMEOUT_MS);
            ctl.signal.addEventListener('abort', () => rej(new Error('aborted by user')), { once: true });
          }),
        ]);
      } catch (e) {
        ok = false;
        result = String(e?.message || e);
      }
      if (this.state === 'killed') return;
      const ms = Math.round(performance.now() - t0);
      this.log('tool', { id: c.id, name: c.name, args: c.args, status: ok ? 'ok' : 'error', result, ms });
      await this.#result(c.id, ok, result);
    }
    if (this.state === 'acting') this.#set('thinking');
  }

  async #result(id, ok, result) {
    try {
      const r = await this.cmd('tool_result', { id, ok, result });
      if (r.ev === 'resumed') this.#set('thinking');
    } catch (e) {
      if (e.message !== 'killed') this.log('error', { message: e.message });
    }
  }
}
