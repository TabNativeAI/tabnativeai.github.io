// Optional WebLLM (MLC WebGPU) backend alongside GGUF and Transformers.js.
// Dynamically imported from CDN only when the user loads a WebLLM model.

const WEBLLM_CDN = 'https://cdn.jsdelivr.net/npm/@mlc-ai/web-llm/+esm';

let webllmMod = null;
export async function getWebllm() {
  if (typeof location !== 'undefined' && location.protocol === 'chrome-extension:') {
    throw new Error('WebLLM CDN backend is only available in the web app (use GGUF models in the extension).');
  }
  if (!webllmMod) webllmMod = await import(WEBLLM_CDN);
  return webllmMod;
}

export async function prepareWebllmConfig(modelId, libModelId) {
  const { prebuiltAppConfig } = await getWebllm();
  if (!libModelId) return prebuiltAppConfig;
  const base = prebuiltAppConfig.model_list.find((m) => m.model_id === libModelId);
  if (!base) throw new Error(`WebLLM prebuilt lib not found for ${libModelId}`);
  const tcUrl = `https://huggingface.co/${modelId}/resolve/main/tensor-cache.json`;
  const cache = await caches.open('webllm/model');
  if (!(await cache.match(tcUrl))) {
    let r = await fetch(tcUrl);
    if (!r.ok) r = await fetch(`https://huggingface.co/${modelId}/resolve/main/ndarray-cache.json`);
    if (r.ok) await cache.put(tcUrl, new Response(await r.blob(), { status: 200, headers: { 'Content-Type': 'application/json' } }));
  }
  return {
    model_list: [
      ...prebuiltAppConfig.model_list,
      { model: `https://huggingface.co/${modelId}`, model_id: modelId, model_lib: base.model_lib, vram_required_MB: base.vram_required_MB, low_resource_required: base.low_resource_required },
    ],
  };
}

function parseToolCalls(text) {
  const calls = [];
  const push = (raw) => {
    const s = raw.trim().replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/, '').trim();
    try {
      const obj = JSON.parse(s);
      if (obj && typeof obj.name === 'string' && ('arguments' in obj || text.includes('<tool_call>'))) {
        const args = typeof obj.arguments === 'string'
          ? (() => { try { return JSON.parse(obj.arguments); } catch { return { input: obj.arguments }; } })()
          : (obj.arguments ?? {});
        calls.push([obj.name, args]);
      }
    } catch {}
  };
  for (const m of text.matchAll(/<tool_call>\s*([\s\S]*?)\s*<\/tool_call>/g)) push(m[1]);
  if (!calls.length) {
    for (const m of text.matchAll(/\{[^{}]*"name"\s*:\s*"[^"]+"[^{}]*"arguments"\s*:\s*(?:\{[^{}]*\}|"[^"]*")\s*\}/g)) push(m[0]);
  }
  return calls;
}

export class WebllmBackend {
  constructor(postEvent) {
    this.postEvent = postEvent;
    this.engine = null;
    this.modelId = '';
    this.msgs = [];
    this.cfg = {
      system: '',
      tools: [],
      temperature: 0.4,
      top_p: 0.95,
      max_tokens: 768,
      max_steps: 12,
      max_result_chars: 4000,
      think: false,
    };
    this.steps = 0;
    this.nextId = 1;
    this.pending = [];
    this.recentCalls = [];
    this.repeatBlocks = 0;
    this.forceAnswer = false;
    this.stopReq = false;
    this.busy = false;
    this.stats = {};
  }

  async load(modelId, ctx = 4096, onProg, size = 0, libModelId = null) {
    const { CreateMLCEngine } = await getWebllm();
    await this.unload();
    const total = size || 100;
    onProg?.(0, total);
    const appConfig = await prepareWebllmConfig(modelId, libModelId);
    this.engine = await CreateMLCEngine(modelId, {
      appConfig,
      initProgressCallback: (r) => {
        if (!onProg) return;
        let frac = typeof r.progress === 'number' ? r.progress : 0;
        if (frac === 0 && typeof r.text === 'string') {
          const m = r.text.match(/\[(\d+)\/(\d+)\]/);
          if (m && +m[2] > 0) frac = +m[1] / +m[2];
        }
        onProg(Math.min(total - 1, Math.round(frac * total)), total);
      },
      logLevel: 'ERROR',
    });
    onProg?.(total, total);
    this.modelId = modelId;
    this.msgs = [];
    return {
      arch: 'mlc',
      name: modelId,
      ctx: ctx || 4096,
      train_ctx: 32768,
      backend: 'webllm-webgpu',
      quant: 'q4f16_1',
      bytes: size,
      kv_bytes: 0,
    };
  }

  async unload() {
    if (this.engine) {
      try { await this.engine.unload(); } catch {}
    }
    this.engine = null;
    this.msgs = [];
    this.pending = [];
    this.busy = false;
  }

  configure(cfg = {}) {
    Object.assign(this.cfg, cfg);
  }

  #systemText() {
    let s = this.cfg.system || '';
    if (this.forceAnswer) {
      return s + '\n\nDo not call any tools. Answer the user directly using the information you already have.';
    }
    const active = (this.cfg.tools || []).filter((t) => t.mode !== 'off');
    if (active.length) {
      s += '\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>';
      for (const t of active) {
        s += '\n' + JSON.stringify({ type: 'function', function: { name: t.name, description: t.description, parameters: t.parameters } });
      }
      s += '\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>\n\nOnly call a tool when strictly necessary. Never echo "# Tools" or output JSON for greetings, identity questions, or general conversation—answer directly in plain text. Never repeat a tool call with identical arguments.';
    }
    return s;
  }

  cmd(name, arg = {}) {
    switch (name) {
      case 'configure':
        this.configure(arg);
        return { ok: true };
      case 'reset':
        this.msgs = [];
        this.pending = [];
        this.recentCalls = [];
        this.repeatBlocks = 0;
        this.forceAnswer = false;
        this.steps = 0;
        this.engine?.resetChat?.();
        return { ok: true };
      case 'context': {
        const sys = this.#systemText();
        const lines = (sys ? [{ role: 'system', content: sys }] : []).concat(this.msgs);
        return { text: lines.map((m) => `[${m.role}]\n${m.content}`).join('\n\n') };
      }
      case 'stop':
        this.stopReq = true;
        this.engine?.interruptGenerate?.();
        return { ev: 'stopped' };
      case 'user':
        if (this.busy) return { ev: 'error', message: 'agent is busy' };
        for (const c of this.pending.splice(0)) {
          this.msgs.push({ role: 'user', content: `<tool_response>\n[${c.name}] Cancelled: the user sent a new message instead.\n</tool_response>` });
        }
        this.msgs.push({ role: 'user', content: arg.text || '' });
        this.steps = 0;
        this.recentCalls = [];
        this.repeatBlocks = 0;
        this.forceAnswer = false;
        this.#runTurn();
        return { ev: 'started' };
      case 'tool_result': {
        const idx = this.pending.findIndex((c) => c.id === arg.id);
        if (idx < 0) return { ev: 'error', message: 'unknown tool call id' };
        const call = this.pending.splice(idx, 1)[0];
        const ok = arg.ok !== false;
        let text = typeof arg.result === 'string' ? arg.result : JSON.stringify(arg.result ?? '');
        if (!ok) text = 'Error: ' + text;
        if (text.length > this.cfg.max_result_chars) {
          text = text.slice(0, this.cfg.max_result_chars) + '\n…[truncated]';
        }
        const argsKey = JSON.stringify(call.args ?? {});
        const same = this.recentCalls.some((x) => x.name === call.name && x.args === argsKey && x.result === text);
        this.recentCalls.push({ name: call.name, args: argsKey, result: text });
        const content = same
          ? `${text}\n[Note: this returned the same result as your previous identical call. Do not repeat it; use what you have or answer the user.]`
          : text;
        this.msgs.push({ role: 'user', content: `<tool_response>\n${content}\n</tool_response>` });
        if (this.pending.length === 0) {
          this.#runTurn();
          return { ev: 'resumed' };
        }
        return { ev: 'ok', pending: this.pending.length };
      }
      default:
        return { ev: 'error', message: `unsupported command for WebLLM backend: ${name}` };
    }
  }

  async #runTurn() {
    if (!this.engine) return;
    this.busy = true;
    this.stopReq = false;
    try {
      const sys = this.#systemText();
      const promptMsgs = (sys ? [{ role: 'system', content: sys }] : []).concat(this.msgs);
      const t0 = performance.now();
      let firstTok = null;
      let tokN = 0;
      let reply = '';
      let usage = null;

      const stream = await this.engine.chat.completions.create({
        messages: promptMsgs,
        stream: true,
        stream_options: { include_usage: true },
        temperature: this.cfg.temperature ?? 0.4,
        top_p: this.cfg.top_p ?? 0.95,
        max_tokens: this.cfg.max_tokens || 768,
        extra_body: { enable_thinking: !!this.cfg.think },
      });

      for await (const chunk of stream) {
        if (chunk.usage) usage = chunk.usage;
        const delta = chunk.choices?.[0]?.delta?.content ?? '';
        if (!delta) continue;
        tokN++;
        const now = performance.now();
        if (firstTok === null) {
          firstTok = now;
          this.postEvent({ ev: 'prefill', done: 1, total: 1, ms: now - t0 });
        }
        reply += delta;
        const dt = Math.max(1e-3, (now - firstTok) / 1000);
        const tps = tokN > 1 ? (tokN - 1) / dt : 0;
        this.postEvent({ ev: 'token', text: delta, n: tokN, tps });
      }

      const tEnd = performance.now();
      const promptToks = usage?.prompt_tokens ?? promptMsgs.reduce((a, m) => a + Math.ceil((m.content?.length || 0) / 4), 0);
      const compToks = usage?.completion_tokens ?? tokN;
      const prefillMs = Math.max(1, (firstTok ?? tEnd) - t0);
      const genEl = Math.max(1e-3, (tEnd - (firstTok ?? tEnd)) / 1000);
      const genTps = usage?.extra?.decode_tokens_per_s ?? (compToks > 1 ? (compToks - 1) / genEl : 0);
      const prefillTps = usage?.extra?.prefill_tokens_per_s ?? (promptToks / (prefillMs / 1000));
      this.stats = {
        gen_tokens: compToks,
        gen_tps: genTps,
        prompt_tokens: promptToks,
        prefill_tokens: promptToks,
        prefill_tps: prefillTps,
        ctx_used: promptToks + compToks,
        ctx_max: 4096,
      };

      this.msgs.push({ role: 'assistant', content: reply });
      const wasForced = this.forceAnswer;
      this.forceAnswer = false;
      const calls = (this.stopReq || wasForced) ? [] : parseToolCalls(reply);
      if (!calls.length) {
        this.busy = false;
        this.postEvent({ ev: 'done', reason: this.stopReq ? 'stopped' : 'stop', stats: this.stats });
        return;
      }

      this.steps++;
      if (this.steps > this.cfg.max_steps) {
        this.busy = false;
        this.postEvent({ ev: 'done', reason: 'max_steps', stats: this.stats });
        return;
      }

      const out = [];
      let autoErrors = 0;
      let stepRepeatBlocks = 0;
      for (const [name, args] of calls) {
        const id = this.nextId++;
        const t = (this.cfg.tools || []).find((x) => x.name === name);
        const mode = t?.mode;
        const argsKey = JSON.stringify(args ?? {});
        const prev = this.recentCalls.filter((x) => x.name === name && x.args === argsKey);
        const isStuck = prev.length >= 2 && prev[prev.length - 1].result === prev[prev.length - 2].result;
        const entry = { id, name, args };
        if (!mode || mode === 'off') {
          const msg = !mode ? `Error: unknown tool '${name}'.` : `Error: tool '${name}' is disabled by the user.`;
          this.msgs.push({ role: 'user', content: `<tool_response>\n${msg}\n</tool_response>` });
          entry.blocked = msg;
          autoErrors++;
        } else if (isStuck) {
          const msg = `Blocked: '${name}' was already called with identical arguments and returned the same result. Stop calling '${name}' and answer the user.`;
          this.msgs.push({ role: 'user', content: `<tool_response>\n${msg}\n</tool_response>` });
          entry.blocked = msg;
          autoErrors++;
          stepRepeatBlocks++;
        } else {
          entry.needs_approval = mode === 'ask';
          this.pending.push({ id, name, args });
        }
        out.push(entry);
      }

      if (stepRepeatBlocks > 0 && stepRepeatBlocks === calls.length) {
        this.repeatBlocks++;
        if (this.repeatBlocks >= 2) {
          this.busy = false;
          this.postEvent({ ev: 'done', reason: 'loop_detected', stats: this.stats });
          return;
        }
        this.forceAnswer = true;
      } else {
        this.repeatBlocks = 0;
      }

      this.postEvent({ ev: 'tool_calls', calls: out, step: this.steps, max_steps: this.cfg.max_steps, stats: this.stats });
      if (this.pending.length === 0 && autoErrors > 0) {
        this.#runTurn();
      } else {
        this.busy = false;
      }
    } catch (e) {
      this.busy = false;
      this.postEvent({ ev: 'error', message: String(e?.message || e) });
    }
  }
}
