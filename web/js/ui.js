// Views. Each view renders one panel and talks to the app only through the objects passed in.

export const $ = (s, el = document) => el.querySelector(s);
export function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (k === 'class') el.className = v;
    else if (k === 'html') el.innerHTML = v;
    else el.setAttribute(k, v === true ? '' : v);
  }
  for (const c of kids.flat()) if (c != null && c !== false) el.append(c instanceof Node ? c : String(c));
  return el;
}
export const fmtBytes = (n) => (n >= 1e9 ? (n / 1e9).toFixed(2) + ' GB' : n >= 1e6 ? (n / 1e6).toFixed(0) + ' MB' : (n / 1e3).toFixed(0) + ' KB');
export function toast(msg, ms = 3000) {
  const t = h('div', { class: 'toast' }, msg);
  document.body.append(t);
  setTimeout(() => t.remove(), ms);
}
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);

/** Tiny markdown: code fences, inline code, bold. */
function md(s) {
  return esc(s)
    .replace(/```(\w*)\n?([\s\S]*?)(```|$)/g, (_, l, c) => `<pre>${c}</pre>`)
    .replace(/`([^`\n]+)`/g, '<code>$1</code>')
    .replace(/\*\*([^*\n]+)\*\*/g, '<b>$1</b>');
}

// ---------------------------------------------------------------------------------------

export class ChatView {
  constructor({ agent, attachments, onSend }) {
    this.agent = agent;
    this.attachments = attachments;
    this.box = $('#messages');
    this.cur = null; // {el, raw}
    this.chips = new Map();
    const input = $('#input');
    this.#attachUi(input);
    $('#composer').addEventListener('submit', (e) => {
      e.preventDefault();
      const v = input.value.trim();
      if (!v && !attachments.pending.length) return;
      input.value = '';
      input.style.height = '';
      onSend(v);
    });
    input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        $('#composer').requestSubmit();
      }
    });
    input.addEventListener('input', () => {
      input.style.height = '';
      input.style.height = Math.min(160, input.scrollHeight) + 'px';
    });
    agent.addEventListener('engine', (e) => this.#engine(e.detail));
    agent.addEventListener('log', (e) => this.#log(e.detail));
  }
  #attachUi(input) {
    const pick = $('#attachPick');
    $('#attachBtn').onclick = () => {
      pick.value = '';
      pick.click();
    };
    pick.onchange = () => this.addFiles(pick.files);
    const view = $('#view-chat');
    view.addEventListener('dragover', (e) => {
      if (![...e.dataTransfer.types].includes('Files')) return;
      e.preventDefault();
      view.classList.add('drop');
    });
    view.addEventListener('dragleave', (e) => e.target === view || !view.contains(e.relatedTarget) ? view.classList.remove('drop') : null);
    view.addEventListener('drop', (e) => {
      view.classList.remove('drop');
      if (!e.dataTransfer.files.length) return;
      e.preventDefault();
      this.addFiles(e.dataTransfer.files);
    });
    input.addEventListener('paste', (e) => {
      if (!e.clipboardData.files.length) return;
      e.preventDefault();
      this.addFiles(e.clipboardData.files);
    });
  }
  async addFiles(files) {
    for (const f of files) {
      try {
        await this.attachments.add(f);
      } catch (e) {
        toast(e.message, 5000);
      }
    }
    this.renderAttachments();
  }
  renderAttachments() {
    const row = $('#attachRow');
    const files = this.attachments.pending;
    row.hidden = !files.length;
    row.replaceChildren(
      ...files.map((f) =>
        h('span', { class: 'file', title: `${f.name} · ${f.text.length.toLocaleString()} characters` }, h('span', {}, '📎 ' + f.name),
          h('button', { type: 'button', 'aria-label': `Remove ${f.name}`, onclick: () => { this.attachments.remove(f.name); this.renderAttachments(); } }, '×'))),
    );
  }
  #scroll() {
    this.box.scrollTop = this.box.scrollHeight;
  }
  clear() {
    this.box.querySelectorAll('.msg,.chip').forEach((e) => e.remove());
    $('#welcome').hidden = false;
    this.cur = null;
    this.chips.clear();
    this.attachments.clear();
    this.renderAttachments();
  }
  user(text, files = []) {
    $('#welcome').hidden = true;
    this.box.append(h('div', { class: 'msg user' }, text, files.length ? h('div', { class: 'files' }, ...files.map((f) => h('span', { class: 'file' }, '📎 ' + f.name))) : null));
    this.cur = null;
    this.#scroll();
  }
  #bubble() {
    if (!this.cur) {
      const el = h('div', { class: 'msg assistant' });
      this.box.append(el);
      this.cur = { el, raw: '' };
    }
    return this.cur;
  }
  #render(c) {
    let raw = c.raw;
    let think = '';
    const m = raw.match(/^\s*<think>([\s\S]*?)(<\/think>|$)/);
    if (m) {
      think = m[1].trim();
      raw = raw.slice(m[0].length);
    } else if (raw.includes('</think>')) {
      const idx = raw.indexOf('</think>');
      think = raw.slice(0, idx).replace(/^\s*<think>/, '').trim();
      raw = raw.slice(idx + 8);
    }
    const visible = raw.replace(/<tool_call>[\s\S]*?(<\/tool_call>|$)/g, '').trim();
    c.el.innerHTML = (think ? `<details class="think"><summary>thinking</summary>${esc(think)}</details>` : '') + md(visible);
    if (!visible && !think && c.done) c.el.remove();
  }
  #engine(ev) {
    if (ev.ev === 'prefill' && ev.done === ev.total) {
      const c = this.#bubble();
      c.raw = ev.prefix || '';
    } else if (ev.ev === 'token' || ((ev.ev === 'done' || ev.ev === 'tool_calls') && ev.text)) {
      const c = this.#bubble();
      c.raw += ev.text || '';
      this.#render(c);
      this.#scroll();
    }
    if (ev.ev === 'done' || ev.ev === 'tool_calls') {
      if (this.cur) {
        this.cur.done = true;
        this.#render(this.cur);
      }
      this.cur = null;
    }
  }
  #log(e) {
    if (e.kind !== 'tool') return;
    let chip = this.chips.get(e.id);
    if (!chip) {
      chip = h('details', { class: 'chip' });
      this.chips.set(e.id, chip);
      this.box.append(chip);
    }
    chip.dataset.status = e.status;
    const args = JSON.stringify(e.args ?? {});
    chip.replaceChildren(
      ...[h('summary', {}, h('b', {}, e.name), h('span', { class: 'muted' }, args.length > 60 ? args.slice(0, 60) + '…' : args), e.ms != null ? h('span', { class: 'muted' }, `${e.ms}ms`) : null),
      h('pre', {}, `args: ${JSON.stringify(e.args ?? {}, null, 1)}${e.result != null ? `\n\nresult (${e.status}):\n${String(e.result).slice(0, 4000)}` : ''}`),
      e.status === 'awaiting'
        ? h('div', { class: 'approve' },
            h('button', { class: 'btn small primary', type: 'button', onclick: () => this.agent.approve(e.id, true) }, 'Approve'),
            h('button', { class: 'btn small', type: 'button', onclick: () => this.agent.approve(e.id, false) }, 'Deny'))
        : null].filter(Boolean),
    );
    if (e.status === 'awaiting') chip.open = true;
    this.#scroll();
  }
}

// ---------------------------------------------------------------------------------------

export class ModelsView {
  constructor({ models, agent, prefs, onLoad, onOpenDisk, onImport }) {
    Object.assign(this, { models, agent, prefs, onLoad });
    this.list = $('#modelList');
    models.addEventListener('change', () => this.render());
    agent.addEventListener('state', () => this.render());
    agent.addEventListener('load', (e) => this.progress(e.detail.loaded, e.detail.total, 'Loading into memory'));
    $('#openDisk').onclick = () => this.#pick(onOpenDisk);
    $('#importDisk').onclick = () => this.#pick(onImport);
    $('#modelFilter').onchange = () => this.render();
    $('#hfForm').addEventListener('submit', (e) => {
      e.preventDefault();
      this.search($('#hfQuery').value.trim());
    });
  }
  #pick(fn) {
    const inp = $('#filePick');
    inp.value = '';
    inp.onchange = () => inp.files[0] && fn(inp.files[0]);
    inp.click();
  }
  progress(loaded, total, label) {
    const bar = $('#loadBar');
    bar.hidden = loaded >= total;
    bar.firstElementChild.style.width = `${(loaded / total) * 100}%`;
    bar.lastElementChild.textContent = `${label} ${fmtBytes(loaded)} / ${fmtBytes(total)}`;
  }
  async storage(u) {
    $('#storage').textContent = `Storage: ${fmtBytes(u.used)} used of ${fmtBytes(u.quota)}${u.persisted ? ' · persistent' : ''}`;
  }
  render() {
    const active = this.agent.model?.name;
    const busy = this.agent.state === 'loading';
    const filter = $('#modelFilter')?.value || 'all';
    const items = this.models.list()
      .filter((m) => filter === 'all' || (filter === 'webllm' ? !!m.webllm : !m.webllm))
      .sort((a, b) => (b.status === 'ready') - (a.status === 'ready') || (b.rec ? 1 : 0) - (a.rec ? 1 : 0) || (a.size || 0) - (b.size || 0));
    this.list.replaceChildren(
      ...items.map((m) => {
        const pct = m.size ? Math.floor(((m.loaded || 0) / m.size) * 100) : 0;
        const acts = [];
        const B = (label, fn, extra = {}) => h('button', { class: 'btn small', type: 'button', onclick: fn, ...extra }, label);
        if (m.status === 'ready') {
          if (active === m.file) acts.push(B('Unload', () => this.agent.unload()));
          else acts.push(B('Load', () => this.onLoad(m.webllm ? { name: m.file, webllm: true, repo: m.repo, libModelId: m.libModelId, size: m.size } : { name: m.file }), { class: 'btn small primary', disabled: busy }));
          if (!m.webllm) acts.push(B('Save to disk', () => this.models.saveToDisk(m.file).then((n) => toast('Saved ' + n)).catch((e) => e.name !== 'AbortError' && toast(e.message))));
          acts.push(B('Delete', () => confirm(`Delete ${m.file} from the browser library?`) && this.models.remove(m.file)));
        } else if (m.status === 'downloading' || m.status === 'retrying') {
          acts.push(B('Pause', () => this.models.pause(m.file)));
        } else if (m.status === 'paused' || m.status === 'error') {
          if (m.url || m.webllm) acts.push(B('Resume', () => this.#dl(m.file), { class: 'btn small primary' }));
          acts.push(B('Delete', () => this.models.remove(m.file)));
        } else if (m.status === 'webllm' || m.status === 'remote') {
          acts.push(B('Download', () => this.#dl(m.file), { class: 'btn small primary' }));
        }
        const tags = (m.tags || []).map((t) => h('span', { class: 'tag ' + t }, t));
        if (m.rec) tags.unshift(h('span', { class: 'tag rec' }, 'recommended'));
        const sub = [m.file, m.size ? fmtBytes(m.size) : '', m.arch || m.inspect?.arch || '', m.inspect ? `${(m.inspect.params / 1e9).toFixed(2)}B params` : ''].filter(Boolean).join(' · ');
        return h('div', { class: 'item' + (active === m.file ? ' active' : ''), 'data-file': m.file },
          h('div', { class: 'main' },
            h('div', { class: 'title' }, m.name || m.file, ...tags, active === m.file ? h('span', { class: 'tag rec' }, 'loaded') : null),
            h('div', { class: 'sub' }, sub),
            ['downloading', 'retrying', 'paused', 'error'].includes(m.status)
              ? h('div', { class: 'progress', style: 'margin-top:4px' }, h('div', { style: `width:${pct}%` }), h('span', {}, `${m.status} ${pct}% · ${fmtBytes(m.loaded || 0)} / ${fmtBytes(m.size || 0)}${m.message ? ' · ' + m.message : ''}`))
              : null),
          h('div', { class: 'acts' }, ...acts));
      }),
    );
  }
  #dl(file) {
    this.models.download(file).catch((e) => toast(e.message, 7000));
  }
  async search(q) {
    const out = $('#hfResults');
    out.replaceChildren(h('div', { class: 'muted' }, 'Searching…'));
    try {
      const { hfSearch } = await import('./models.js');
      const repos = await hfSearch(q);
      out.replaceChildren(
        ...repos.map((r) => {
          const box = h('div', { class: 'item' },
            h('div', { class: 'main' }, h('div', { class: 'title' }, r.repo), h('div', { class: 'sub' }, `${r.downloads.toLocaleString()} downloads`)),
            h('div', { class: 'acts' }, h('button', { class: 'btn small', type: 'button', onclick: () => this.#files(r.repo, box) }, 'Files')));
          return box;
        }),
      );
      if (!repos.length) out.replaceChildren(h('div', { class: 'muted' }, 'No GGUF repos found.'));
    } catch (e) {
      out.replaceChildren(h('div', { class: 'muted' }, e.message));
    }
  }
  async #files(repo, box) {
    const { hfFiles, MAX_MODEL_BYTES } = await import('./models.js');
    const list = h('div', { class: 'list', style: 'width:100%' }, h('div', { class: 'muted' }, 'Loading…'));
    box.append(list);
    try {
      const files = await hfFiles(repo);
      list.replaceChildren(
        ...files.map((f) =>
          h('div', { class: 'item' },
            h('div', { class: 'main' }, h('div', {}, f.file), h('div', { class: 'sub' }, fmtBytes(f.size) + (f.size > MAX_MODEL_BYTES ? ' · too large' : ''))),
            h('button', {
              class: 'btn small', type: 'button', disabled: f.size > MAX_MODEL_BYTES,
              onclick: () => {
                const name = this.models.addRemote(f);
                this.#dl(name);
              },
            }, 'Download'))),
      );
      if (!files.length) list.replaceChildren(h('div', { class: 'muted' }, 'No .gguf files.'));
    } catch (e) {
      list.replaceChildren(h('div', { class: 'muted' }, e.message));
    }
  }
}

// ---------------------------------------------------------------------------------------

export class ToolsView {
  constructor({ tools, prefs }) {
    Object.assign(this, { tools, prefs });
    $('#presets').addEventListener('click', (e) => {
      const p = e.target.dataset.preset;
      if (!p) return;
      const modes = {};
      for (const t of tools.list()) {
        modes[t.name] = p === 'off' ? 'off' : p === 'auto' ? (t.risk === 'code' ? 'off' : 'auto') : p === 'read' ? (t.risk === 'read' ? 'auto' : 'off') : t.risk === 'read' ? 'auto' : t.risk === 'code' ? 'off' : 'ask';
      }
      prefs.setModes(modes);
      this.render();
    });
    const ms = $('#maxSteps');
    ms.value = prefs.settings.max_steps;
    ms.onchange = () => prefs.set({ max_steps: Math.max(0, +ms.value || 0) });
  }
  render() {
    const modes = this.prefs.modes;
    const groups = { core: 'Core', web: 'Web', files: 'Files', tab: 'Browser tab' };
    $('#toolList').replaceChildren(
      ...this.tools.list().map((t) => {
        const mode = modes[t.name] ?? t.defaultMode;
        const seg = h('div', { class: 'seg', role: 'radiogroup', 'aria-label': t.name },
          ...['auto', 'ask', 'off'].map((m) =>
            h('button', { type: 'button', 'data-mode': m, class: m === mode ? 'on' : '', onclick: () => { this.prefs.setModes({ ...this.prefs.modes, [t.name]: m }); this.render(); } }, m[0].toUpperCase() + m.slice(1))));
        return h('div', { class: 'item' },
          h('div', { class: 'main' }, h('div', { class: 'title' }, t.name, h('span', { class: 'tag' }, groups[t.group] || t.group), h('span', { class: 'risk' }, ' ' + t.risk)), h('div', { class: 'sub' }, t.description)),
          seg);
      }),
    );
  }
}

// ---------------------------------------------------------------------------------------

export class LogView {
  constructor({ agent }) {
    this.agent = agent;
    this.entries = [];
    this.list = $('#logList');
    agent.addEventListener('log', (e) => this.add(e.detail));
    agent.addEventListener('engine', (e) => this.#stats(e.detail));
    $('#logFilter').onchange = () => this.render();
    $('#clearLog').onclick = () => {
      this.entries = [];
      this.render();
    };
    $('#exportLog').onclick = () => {
      const a = h('a', { href: URL.createObjectURL(new Blob([JSON.stringify(this.entries, null, 2)], { type: 'application/json' })), download: `tabnative-log-${Date.now()}.json` });
      a.click();
    };
    $('#showContext').onclick = async () => {
      const v = $('#contextView');
      if (!v.hidden) return (v.hidden = true);
      try {
        const r = await agent.cmd('context');
        v.textContent = r.text ?? r.message;
      } catch (e) {
        v.textContent = e.message;
      }
      v.hidden = false;
    };
    $('#selftest').onclick = async () => {
      try {
        const r = await agent.cmd('selftest');
        agent.log(r.ok ? 'model' : 'error', { message: `self-test ${r.ok ? 'passed' : 'FAILED'}: ` + r.kernels.map((k) => `${k.type} ${k.pass ? '✓' : '✕'}`).join(' ') + ` · calc ${r.calc ? '✓' : '✕'} · json ${r.json ? '✓' : '✕'}` });
      } catch (e) {
        agent.log('error', { message: e.message });
      }
    };
  }
  #stats(ev) {
    const s = ev.stats;
    const m = this.agent.model?.info;
    if (!s && ev.ev !== 'token') return;
    const st = s || this.agent.stats || {};
    const parts = [];
    if (m) parts.push(['model', `${m.name} (${m.arch}, ${(m.quant || 'onnx').split(' ')[0]})`], ['ctx', `${st.prompt_tokens ?? 0}/${m.ctx}`]);
    if (st.cached_tokens != null) parts.push(['cached', st.cached_tokens]);
    if (st.prefill_tps) parts.push(['prefill', `${st.prefill_tps.toFixed(1)} tok/s`]);
    if (ev.ev === 'token') parts.push(['gen', `${ev.tps.toFixed(1)} tok/s`]);
    else if (st.gen_tps) parts.push(['gen', `${st.gen_tps.toFixed(1)} tok/s`]);
    if (m) parts.push(['memory', fmtBytes(m.bytes + m.kv_bytes)]);
    $('#stats').replaceChildren(...parts.map(([k, v]) => h('span', {}, k + ' ', h('b', {}, String(v)))));
  }
  add(e) {
    this.entries.push(e);
    if (this.entries.length > 2000) this.entries.shift();
    $('#logCount').textContent = this.entries.filter((x) => x.kind === 'tool' && x.status !== 'running').length || '';
    this.render(e);
  }
  #row(e) {
    const t = new Date(e.t).toLocaleTimeString([], { hour12: false });
    let d = e.message ?? e.text ?? '';
    if (e.kind === 'tool') d = `${e.name}(${JSON.stringify(e.args ?? {})}) → ${e.status}${e.ms != null ? ` in ${e.ms}ms` : ''}${e.result != null ? '\n' + String(e.result).slice(0, 600) : ''}`;
    if (e.kind === 'done' && e.stats) d += ` · ${e.stats.gen_tokens} tokens @ ${(e.stats.gen_tps ?? 0).toFixed(1)} tok/s`;
    return h('div', { class: 'e', 'data-kind': e.kind }, h('span', { class: 't' }, t), h('span', { class: 'k' }, e.kind), h('span', { class: 'd' }, d));
  }
  render(one) {
    const f = $('#logFilter').value;
    const ok = (e) => f === 'all' || e.kind === f || (f === 'error' && e.status === 'error');
    if (one) {
      if (ok(one)) this.list.prepend(this.#row(one));
      return;
    }
    this.list.replaceChildren(...this.entries.filter(ok).reverse().map((e) => this.#row(e)));
  }
}

// ---------------------------------------------------------------------------------------

export class SettingsView {
  constructor({ prefs, fields }) {
    const form = $('#settingsForm');
    const grid = h('div', { class: 'grid' });
    for (const f of fields) {
      const v = prefs.settings[f.key];
      let input;
      if (f.type === 'textarea') input = h('textarea', { name: f.key }, v);
      else if (f.type === 'checkbox') input = h('input', { type: 'checkbox', name: f.key, checked: !!v });
      else input = h('input', { type: 'number', name: f.key, value: v, step: f.step ?? 1, min: f.min, max: f.max });
      input.onchange = () => prefs.set({ [f.key]: f.type === 'checkbox' ? input.checked : f.type === 'textarea' ? input.value : +input.value });
      const field = h('label', { class: 'field' + (f.type === 'checkbox' ? ' inline' : ''), title: f.help || '' }, f.label, input);
      (f.type === 'textarea' ? form : grid).append(field);
    }
    form.append(grid, h('button', { class: 'btn', type: 'button', onclick: () => { prefs.reset(); location.reload(); } }, 'Reset to defaults'));
  }
}
