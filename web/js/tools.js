// Tool registry and tool providers.
// A tool is { name, description, parameters (JSON schema), group, risk: 'read'|'act'|'code',
//             defaultMode: 'auto'|'ask'|'off', run(args, ctx) -> string | object }.
// The registry knows nothing about concrete tools; providers are injected by the app.

export class ToolRegistry {
  #tools = new Map();
  register(...tools) {
    for (const t of tools) this.#tools.set(t.name, t);
    return this;
  }
  list() {
    return [...this.#tools.values()];
  }
  get(name) {
    return this.#tools.get(name);
  }
  /** Tool manifest for the engine, with the user's per-tool modes applied. */
  manifest(modes) {
    return this.list().map((t) => ({ name: t.name, description: t.description, parameters: t.parameters, mode: modes[t.name] ?? t.defaultMode }));
  }
  async run(name, args, ctx) {
    const t = this.#tools.get(name);
    if (!t) throw new Error(`unknown tool ${name}`);
    const r = await t.run(args ?? {}, ctx);
    return typeof r === 'string' ? r : JSON.stringify(r);
  }
}

const obj = (props, required = []) => ({ type: 'object', properties: props, required });
const str = (description) => ({ type: 'string', description });

/** Tools that work everywhere. `native(name, args)` runs a Rust tool inside the engine. */
export function coreTools({ native, memory }) {
  return [
    {
      name: 'calculator', group: 'core', risk: 'read', defaultMode: 'auto',
      description: 'Evaluate a math expression exactly (+ - * / % ^, sqrt, sin, log, min, max, pi...).',
      parameters: obj({ expression: str('e.g. "(3+4)*2^10"') }, ['expression']),
      run: async (a) => {
        const r = await native('calculator', a);
        if (!r.ok) throw new Error(r.result);
        return r.result;
      },
    },
    {
      name: 'current_time', group: 'core', risk: 'read', defaultMode: 'auto',
      description: "Get the user's current local date and time.",
      parameters: obj({}),
      run: () => new Date().toString(),
    },
    {
      name: 'memory_save', group: 'core', risk: 'act', defaultMode: 'auto',
      description: 'Save a short note to long-term memory (persists across sessions).',
      parameters: obj({ note: str('text to remember') }, ['note']),
      run: (a) => {
        const notes = memory.load();
        notes.push({ t: Date.now(), note: String(a.note ?? '').slice(0, 500) });
        memory.store(notes.slice(-50));
        return 'saved';
      },
    },
    {
      name: 'memory_read', group: 'core', risk: 'read', defaultMode: 'auto',
      description: 'Read all notes saved in long-term memory.',
      parameters: obj({}),
      run: () => memory.load().map((n) => `- ${n.note}`).join('\n') || '(memory is empty)',
    },
  ];
}

/** Network tools. In the extension, host permissions let fetch bypass CORS. */
export function webTools({ native, maxChars }) {
  return [
    {
      name: 'fetch_url', group: 'web', risk: 'read', defaultMode: 'auto',
      description: 'Download a web page and return its readable text.',
      parameters: obj({ url: str('absolute http(s) URL') }, ['url']),
      run: async (a, ctx) => {
        const u = new URL(a.url);
        if (!/^https?:$/.test(u.protocol)) throw new Error('only http(s) URLs');
        const r = await fetch(u, { signal: ctx?.signal, credentials: 'omit' });
        const ct = r.headers.get('content-type') || '';
        const body = await r.text();
        let text = body;
        if (ct.includes('html') || /^\s*</.test(body)) text = (await native('html_to_text', { html: body })).result;
        return `HTTP ${r.status} ${u.href}\n\n${text.slice(0, maxChars())}`;
      },
    },
    {
      name: 'wikipedia_search', group: 'web', risk: 'read', defaultMode: 'auto',
      description: 'Search Wikipedia and return the top results with short summaries.',
      parameters: obj({ query: str('search terms') }, ['query']),
      run: async (a, ctx) => {
        const q = new URLSearchParams({ action: 'query', list: 'search', srsearch: a.query, format: 'json', origin: '*', srlimit: '5' });
        const r = await (await fetch(`https://en.wikipedia.org/w/api.php?${q}`, { signal: ctx?.signal })).json();
        const hits = r.query?.search ?? [];
        if (!hits.length) return 'No results.';
        const top = hits[0].title;
        let summary = '';
        try {
          const s = await (await fetch(`https://en.wikipedia.org/api/rest_v1/page/summary/${encodeURIComponent(top.replace(/ /g, '_'))}`, { signal: ctx?.signal })).json();
          summary = s.extract || '';
        } catch {}
        const others = hits.slice(1).map((h) => `- ${h.title}`).join('\n');
        return `Top result: ${top}\n${summary}\nhttps://en.wikipedia.org/wiki/${encodeURIComponent(top.replace(/ /g, '_'))}\n\nOther results:\n${others}`;
      },
    },
    {
      name: 'run_js', group: 'web', risk: 'code', defaultMode: 'off',
      description: 'Run JavaScript in an isolated sandbox (no DOM/network access to this app) and return the result of the last expression.',
      parameters: obj({ code: str('JavaScript source') }, ['code']),
      run: (a, ctx) => sandboxEval(String(a.code ?? ''), ctx?.signal),
    },
  ];
}

/** Tools over files the user attached to the chat. `attachments` is an Attachments store. */
export function fileTools({ attachments, maxChars }) {
  return [
    {
      name: 'read_attachment', group: 'files', risk: 'read', defaultMode: 'auto',
      description: 'Read part of a file the user attached to this chat, starting at a character offset.',
      parameters: obj({ name: str('file name as shown in the message'), offset: { type: 'integer', description: 'character offset, 0 = start' } }, ['name']),
      run: (a) => attachments.read(a.name, a.offset ?? 0, maxChars()),
    },
  ];
}

/** Evaluate code in a sandboxed, opaque-origin iframe with a timeout. */
function sandboxEval(code, signal) {
  return new Promise((resolve, reject) => {
    const f = document.createElement('iframe');
    f.sandbox = 'allow-scripts';
    f.style.display = 'none';
    const id = Math.random().toString(36).slice(2);
    const done = (fn, v) => {
      clearTimeout(timer);
      window.removeEventListener('message', onMsg);
      f.remove();
      fn(v);
    };
    const onMsg = (e) => {
      if (e.source === f.contentWindow && e.data?.id === id) e.data.ok ? done(resolve, e.data.v) : done(reject, new Error(e.data.v));
    };
    const timer = setTimeout(() => done(reject, new Error('timeout after 5s')), 5000);
    signal?.addEventListener('abort', () => done(reject, new Error('aborted')), { once: true });
    window.addEventListener('message', onMsg);
    const src = `<script>(async()=>{let r;try{r=await (0,eval)(${JSON.stringify(code)});parent.postMessage({id:${JSON.stringify(id)},ok:true,v:typeof r==='string'?r:JSON.stringify(r)??String(r)},'*')}catch(e){parent.postMessage({id:${JSON.stringify(id)},ok:false,v:String(e)},'*')}})()<\/script>`;
    f.srcdoc = src;
    document.body.appendChild(f);
  });
}

/**
 * Browser-tab tools (Chrome extension only). `tabs` is an adapter over chrome.tabs/scripting
 * (see tab-adapter.js) so these definitions stay platform-agnostic.
 */
export function tabTools({ tabs, maxChars }) {
  const t = (name, risk, description, parameters, run) => ({ name, group: 'tab', risk, defaultMode: 'auto', description, parameters, run });
  return [
    t('tab_read', 'read', 'Read the current browser tab: URL, title, visible text and numbered interactive elements. Call this before clicking or typing.', obj({}), () => tabs.read(maxChars())),
    t('tab_click', 'act', 'Click an interactive element by its number from tab_read.', obj({ id: { type: 'integer', description: 'element number' } }, ['id']), (a) => tabs.click(+a.id)),
    t('tab_type', 'act', 'Type text into an input element by number; optionally press Enter to submit.', obj({ id: { type: 'integer' }, text: str('text to type'), submit: { type: 'boolean' } }, ['id', 'text']), (a) => tabs.type(+a.id, String(a.text ?? ''), !!a.submit)),
    t('tab_scroll', 'read', 'Scroll the current tab up or down by one screen.', obj({ direction: { type: 'string', enum: ['up', 'down'] } }, ['direction']), (a) => tabs.scroll(a.direction === 'up' ? -1 : 1)),
    t('tab_navigate', 'act', 'Open a URL in the current tab and wait for it to load.', obj({ url: str('absolute URL') }, ['url']), (a) => tabs.navigate(a.url)),
    t('tab_back', 'act', 'Go back in the current tab history.', obj({}), () => tabs.back()),
    t('tabs_list', 'read', 'List open tabs in this window (id, title, url).', obj({}), () => tabs.list()),
    t('tab_open', 'act', 'Open a URL in a new tab and make it the current tab.', obj({ url: str('absolute URL') }, ['url']), (a) => tabs.open(a.url)),
    t('tab_switch', 'act', 'Make another tab (by id from tabs_list) the current tab.', obj({ id: { type: 'integer' } }, ['id']), (a) => tabs.switchTo(+a.id)),
  ];
}
