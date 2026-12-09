// Composition root: creates the concrete objects and injects them where needed.
import { AgentController } from './agent.js';
import { Attachments } from './attachments.js';
import { MediaService } from './media.js';
import { ModelManager } from './models.js';
import * as storage from './storage.js';
import { ChromeTabs, chromeAvailable } from './tab-adapter.js';
import { ToolRegistry, coreTools, fileTools, tabTools, webTools } from './tools.js';
import { $, ChatView, LogView, ModelsView, SettingsView, ToolsView, fmtBytes, h, toast } from './ui.js';

const IS_EXT = chromeAvailable();

const BASE_SYSTEM = `You are TabNative, a sharp, autonomous AI agent running locally on the user's device.
Work through requests methodically and end-to-end without asking for confirmation:
- Plan briefly: identify what you already know vs. what requires a tool.
- Use tools proactively when they improve accuracy: use \`calculator\` for all arithmetic/conversions, \`wikipedia_search\` or \`fetch_url\` for factual/web lookup, and \`read_attachment\` (paging by \`offset\`) when an attached file is truncated.
- Only call tools listed in <tools> with their exact \`name\` and schema arguments. Never invent tool names or fabricate results.
- Read each tool result carefully; if a call fails or is incomplete, adjust arguments or try another approach until resolved.
- Answer simple general-knowledge questions directly, and finish with a clear, concise answer grounded in observed results.`;
const EXT_SYSTEM = `\nYou can inspect and control the user's active browser tab with the \`tab_*\` tools. When the user refers to "this page", "this site", or anything on screen, call \`tab_read\` first to get the URL, text, and numbered elements, then act with \`tab_click\`, \`tab_type\`, or \`tab_navigate\`. Verify page changes with \`tab_read\` if needed, and never search the web for content already on the page.`;

const DEFAULTS = {
  system: BASE_SYSTEM + (IS_EXT ? EXT_SYSTEM : ''),
  temperature: 0.4, top_p: 0.95, top_k: 40, min_p: 0.05, rep_penalty: 1.0,
  max_tokens: 768, max_steps: 12, ctx: 4096, think: false,
  page_chars: 3000, attach_chars: 6000, max_result_chars: 4000, prefill_chunk: typeof navigator !== 'undefined' && navigator.gpu ? 128 : 32,
  auto_resume: true, auto_load: true, last_model: null,
};

const FIELDS = [
  { key: 'system', label: 'System prompt', type: 'textarea' },
  { key: 'temperature', label: 'Temperature', step: 0.05, min: 0, max: 2, help: '0 = deterministic' },
  { key: 'top_p', label: 'Top-p', step: 0.01, min: 0, max: 1 },
  { key: 'top_k', label: 'Top-k', min: 0, max: 200 },
  { key: 'min_p', label: 'Min-p', step: 0.01, min: 0, max: 1 },
  { key: 'rep_penalty', label: 'Repeat penalty', step: 0.05, min: 1, max: 2 },
  { key: 'max_tokens', label: 'Max tokens / reply', min: 16, max: 8192 },
  { key: 'ctx', label: 'Context size (on load)', min: 256, max: 32768, step: 256, help: 'Larger uses more memory' },
  { key: 'page_chars', label: 'Page text limit (chars)', min: 500, max: 50000, step: 500 },
  { key: 'attach_chars', label: 'Attached text in message (chars)', min: 500, max: 50000, step: 500, help: 'The rest is read with read_attachment' },
  { key: 'max_result_chars', label: 'Tool result limit (chars)', min: 200, max: 50000, step: 100 },
  { key: 'prefill_chunk', label: 'Prefill batch', min: 1, max: 256 },
  { key: 'auto_resume', label: 'Auto-resume downloads', type: 'checkbox' },
  { key: 'auto_load', label: 'Auto-load last model', type: 'checkbox' },
];

/** Preferences persisted in localStorage. */
class Prefs {
  constructor() {
    this.settings = { ...DEFAULTS, ...read('tn.settings', {}) };
    this.modes = read('tn.modes', {});
  }
  set(patch) {
    Object.assign(this.settings, patch);
    // persist only overrides so improved defaults reach existing users
    write('tn.settings', Object.fromEntries(Object.entries(this.settings).filter(([k, v]) => v !== DEFAULTS[k])));
  }
  setModes(m) {
    this.modes = m;
    write('tn.modes', m);
  }
  reset() {
    localStorage.removeItem('tn.settings');
    localStorage.removeItem('tn.modes');
  }
}
function read(k, d) {
  try {
    return JSON.parse(localStorage.getItem(k)) ?? d;
  } catch {
    return d;
  }
}
const write = (k, v) => localStorage.setItem(k, JSON.stringify(v));

// ---------------- wiring ----------------

const prefs = new Prefs();
const memory = { load: () => read('tn.memory', []), store: (v) => write('tn.memory', v) };
const tools = new ToolRegistry();
const tabs = IS_EXT ? new ChromeTabs() : null;

const agent = new AgentController({
  workerUrl: new URL('./engine-worker.js', import.meta.url),
  wasmUrl: new URL('../tn_core.wasm', import.meta.url).href,
  tools,
  getConfig: () => {
    const s = prefs.settings;
    return {
      system: s.system + `\nToday is ${new Date().toDateString()}.`,
      tools: tools.manifest(prefs.modes),
      temperature: s.temperature, top_p: s.top_p, top_k: s.top_k, min_p: s.min_p, rep_penalty: s.rep_penalty,
      max_tokens: s.max_tokens, max_steps: s.max_steps, think: s.think, max_result_chars: s.max_result_chars,
      prefill_chunk: s.prefill_chunk, seed: (Math.random() * 1e9) | 0,
    };
  },
  onIdle: () => tabs?.clearBadge(),
});

const native = (name, args) => agent.native(name, args);
const media = new MediaService({ workerUrl: new URL('./media-worker.js', import.meta.url), wasmUrl: new URL('../tn_core.wasm', import.meta.url).href });
const attachments = new Attachments({ htmlToText: async (html) => (await native('html_to_text', { html })).result, pdfToText: (f) => media.pdfText(f) });
tools.register(
  ...coreTools({ native, memory }),
  ...fileTools({ attachments, maxChars: () => prefs.settings.page_chars }),
  ...webTools({ native, maxChars: () => prefs.settings.page_chars }),
);
if (tabs) tools.register(...tabTools({ tabs, maxChars: () => prefs.settings.page_chars }));

const models = new ModelManager({
  dlWorkerUrl: new URL('./dl-worker.js', import.meta.url),
  inspector: (bytes, total) => agent.inspect(bytes, total),
});

// ---------------- actions ----------------

async function loadModel(source) {
  if (agent.state === 'loading') return;
  const entry = source.name ? models.get(source.name) : null;
  const src = entry?.webllm && !source.webllm
    ? { ...source, webllm: true, repo: entry.repo, libModelId: entry.libModelId, size: entry.size }
    : source;
  show('chat');
  try {
    const info = await agent.load(src, prefs.settings.ctx);
    if (src.name) prefs.set({ last_model: src.name });
    $('#activity').hidden = true;
    toast(`Loaded ${info.name} · ${info.arch} · ctx ${info.ctx}${info.backend ? ' · ' + info.backend : ''}`);
  } catch (e) {
    toast('Load failed: ' + e.message, 6000);
  }
}

async function send(text) {
  if (!agent.model) {
    toast('Load a model first');
    show('models');
    return;
  }
  if (['thinking', 'acting', 'awaiting', 'loading'].includes(agent.state)) {
    toast('Agent is busy — Stop it first');
    return;
  }
  const files = attachments.pending;
  const prompt = (text || 'Please look at the attached file(s).') + attachments.takePrompt(prefs.settings.attach_chars);
  chat.user(text, files);
  chat.renderAttachments();
  try {
    await agent.send(prompt);
  } catch (e) {
    toast(e.message);
  }
}

function show(view) {
  document.querySelectorAll('nav button').forEach((b) => b.classList.toggle('on', b.dataset.view === view));
  document.querySelectorAll('.view').forEach((v) => v.classList.toggle('on', v.id === 'view-' + view));
  if (view === 'models') {
    modelsView.render();
    storage.usage().then((u) => modelsView.storage(u));
  }
}

// ---------------- views ----------------

const chat = new ChatView({ agent, attachments, onSend: send });
const modelsView = new ModelsView({
  models, agent, prefs,
  onLoad: loadModel,
  onOpenDisk: (f) => loadModel({ file: f }),
  onImport: async (f) => {
    try {
      const name = await models.importFile(f, (l, t) => modelsView.progress(l, t, 'Importing'));
      toast('Imported ' + name);
    } catch (e) {
      toast('Import failed: ' + e.message);
    }
  },
});
const toolsView = new ToolsView({ tools, prefs });
new LogView({ agent });
new SettingsView({ prefs, fields: FIELDS });

$('#tabs').addEventListener('click', (e) => e.target.dataset.view && show(e.target.dataset.view));
$('#modelPill').onclick = () => show('models');
$('#stopBtn').onclick = () => agent.stop();
$('#killBtn').onclick = () => {
  agent.kill();
  media.kill();
};
$('#newChat').onclick = async () => {
  if (agent.model && agent.state === 'idle') await agent.cmd('reset');
  if (agent.stats) agent.stats = { ...agent.stats, prompt_tokens: 0, cached_tokens: 0 };
  chat.clear();
  renderCtx();
};
document.addEventListener('keydown', (e) => {
  if (e.key !== 'Escape') return;
  if (e.shiftKey) agent.kill();
  else if (['thinking', 'acting', 'awaiting'].includes(agent.state)) agent.stop();
});
if (IS_EXT) {
  chrome.runtime.onMessage.addListener((m) => {
    if (m?.type === 'tn-stop') agent.stop();
    if (m?.type === 'tn-kill') agent.kill();
  });
}

const LABELS = { starting: 'starting', nomodel: 'no model', loading: 'loading model', idle: 'ready', thinking: 'thinking', acting: 'using tools', awaiting: 'needs approval', killed: 'killed' };
function renderState() {
  const st = agent.state;
  $('#status').dataset.state = st;
  $('#status b').textContent = LABELS[st] || st;
  const busy = ['thinking', 'acting', 'awaiting'].includes(st);
  $('#stopBtn').disabled = !busy;
  $('#sendBtn').disabled = busy || st === 'loading';
  $('#modelPill').textContent = agent.model ? agent.model.info.name || agent.model.name : st === 'loading' ? 'Loading…' : 'No model';
  $('#modelPill').title = agent.model ? `${agent.model.name}\n${agent.model.info.arch} · ${agent.model.info.quant} · ctx ${agent.model.info.ctx}` : 'Choose a model';
  const wa = $('#welcomeAction');
  if (st === 'killed' || (st === 'nomodel' && prefs.settings.last_model)) {
    const last = agent.lastSource ?? (prefs.settings.last_model ? { name: prefs.settings.last_model } : null);
    wa.replaceChildren(st === 'killed' ? 'Engine was killed. ' : '', last ? h('button', { class: 'btn primary', onclick: () => loadModel(last) }, 'Reload model') : '', ' ', h('button', { class: 'btn', onclick: () => show('models') }, 'Choose model'));
  } else if (st === 'nomodel') {
    wa.replaceChildren(h('button', { class: 'btn primary', onclick: () => show('models') }, 'Get a model'));
  } else if (st === 'idle') {
    wa.replaceChildren(IS_EXT ? 'Try: “Summarize this page” or “Find the search box and search for local LLMs”.' : 'Try: “What is 17.5% of 2,340?” or “Look up WebAssembly on Wikipedia and summarize it”.');
  } else wa.replaceChildren();
}
function renderCtx() {
  const ci = $('#ctxInfo');
  const cp = $('#ctxPick');
  const ctxVal = String(prefs.settings.ctx);
  if (![...cp.options].some((o) => o.value === ctxVal)) cp.add(new Option(`${ctxVal} ctx`, ctxVal));
  cp.value = ctxVal;
  const m = agent.model?.info;
  if (!m) {
    ci.hidden = true;
    return;
  }
  const used = agent.stats?.prompt_tokens ?? 0;
  const max = m.ctx || prefs.settings.ctx;
  const pct = max ? Math.min(100, Math.round((used / max) * 100)) : 0;
  ci.hidden = false;
  ci.dataset.warn = pct >= 80 ? '1' : '0';
  ci.textContent = `ctx ${used.toLocaleString()}/${max.toLocaleString()} (${pct}%)`;
  const kvMb = m.kv_bytes ? ` · KV ${fmtBytes(m.kv_bytes)}` : '';
  const cached = agent.stats?.cached_tokens != null ? ` · cached ${agent.stats.cached_tokens}` : '';
  ci.title = `Context: ${used}/${max} tokens (model train_ctx: ${m.train_ctx ?? '?'})${cached}${kvMb}${m.backend ? ' · ' + m.backend : ''}`;
}
agent.addEventListener('state', () => { renderState(); renderCtx(); });

// live activity strip (transparency)
const act = $('#activity');
agent.addEventListener('load', (e) => {
  const { loaded, total } = e.detail;
  if (total > 0 && loaded < total) {
    act.hidden = false;
    act.textContent = `Loading model… ${Math.floor((loaded / total) * 100)}% (${fmtBytes(loaded)} / ${fmtBytes(total)})`;
  } else {
    act.hidden = true;
  }
});
agent.addEventListener('engine', (e) => {
  const ev = e.detail;
  if (ev.ev === 'prefill') {
    act.hidden = false;
    act.textContent = `Reading prompt… ${ev.done}/${ev.total} tokens`;
  } else if (ev.ev === 'token') {
    act.hidden = false;
    act.textContent = `Writing… ${ev.n} tokens · ${ev.tps.toFixed(1)} tok/s`;
  } else if (ev.ev === 'done') act.hidden = true;
  if (ev.step) $('#stepInfo').textContent = `step ${ev.step}/${ev.max_steps}`;
  if (ev.ev === 'done' || ev.ev === 'tool_calls')   renderCtx();
  window.tn = { agent, models, tools, prefs }; // for debugging from the console
});
agent.addEventListener('log', (e) => {
  const d = e.detail;
  if (d.kind === 'tool' && d.status === 'running') {
    act.hidden = false;
    act.textContent = `Running ${d.name}(${JSON.stringify(d.args).slice(0, 80)})${d.step ? ` · step ${d.step}/${d.max}` : ''}`;
  }
  if (d.kind === 'tool' && d.status === 'awaiting') {
    act.hidden = false;
    act.textContent = `Waiting for your approval: ${d.name}`;
  }
  if (d.kind === 'user') $('#stepInfo').textContent = '';
});
agent.addEventListener('killed', () => {
  const last = agent.lastSource;
  act.hidden = false;
  act.replaceChildren('Engine killed. All activity stopped. ', last ? h('button', { class: 'link', onclick: () => loadModel(last) }, 'Reload model') : '');
});

models.addEventListener('change', () => storage.usage().then((u) => modelsView.storage(u)));

// downloads: auto-load the first finished model so the user doesn't have to
models.addEventListener('downloaded', (e) => {
  toast('Downloaded ' + e.detail);
  storage.usage().then((u) => modelsView.storage(u));
  if (!agent.model && agent.state === 'nomodel') {
    const dm = models.get(e.detail);
    loadModel(dm?.webllm ? { name: e.detail, webllm: true, repo: dm.repo, libModelId: dm.libModelId, size: dm.size } : { name: e.detail });
  }
});

// ---------------- boot ----------------

(async () => {
  renderState();
  toolsView.render();
  try {
    await agent.spawn();
  } catch (e) {
    toast('Engine failed to start: ' + e.message, 8000);
    return;
  }
  await models.refresh(prefs.settings.auto_resume);
  modelsView.render();
  const last = prefs.settings.last_model;
  const lastM = last ? models.get(last) : null;
  if (prefs.settings.auto_load && lastM && (lastM.status === 'ready' || lastM.webllm)) {
    loadModel(lastM.webllm ? { name: last, webllm: true, repo: lastM.repo, libModelId: lastM.libModelId, size: lastM.size } : { name: last });
  } else if (!models.list().some((m) => m.status === 'ready')) show(models.list().some((m) => m.status !== 'remote' && m.status !== 'webllm') ? 'models' : 'chat');
$('#ctxPick').onchange = (e) => {
  const ctx = Number(e.target.value);
  prefs.set({ ctx });
  settingsView.render();
  if (agent.model && agent.lastSource && agent.state === 'idle') loadModel(agent.lastSource);
  else toast(`Context set to ${ctx.toLocaleString()} tokens (applies on next model load)`);
};
$('#thinkToggle').checked = !!prefs.settings.think;
$('#thinkToggle').onchange = (e) => {
  prefs.set({ think: e.target.checked });
  if (agent.model) agent.configure(agent.getConfig());
};
$('#viewCtxBtn').onclick = () => {
  show('log');
  $('#showContext').click();
};
  renderCtx();
  window.tn = { agent, models, tools, prefs }; // for debugging from the console
  document.title = IS_EXT ? 'TabNative.ai' : document.title;
  console.info(`TabNative.ai ready (${IS_EXT ? 'extension' : 'web'} mode). Storage:`, fmtBytes((await storage.usage()).used));
})();
