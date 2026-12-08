// Adapter over chrome.tabs / chrome.scripting used by the tab tools (extension only).
// Functions passed to executeScript run inside the page and must be self-contained.

export function chromeAvailable() {
  return typeof chrome !== 'undefined' && !!chrome.scripting && !!chrome.tabs;
}

export class ChromeTabs {
  constructor({ onActivity } = {}) {
    this.target = null; // tab id the agent works on
    this.onActivity = onActivity ?? (() => {});
  }

  async #tab() {
    if (this.target != null) {
      try {
        return await chrome.tabs.get(this.target);
      } catch {
        this.target = null;
      }
    }
    const [t] = await chrome.tabs.query({ active: true, lastFocusedWindow: true });
    if (!t) throw new Error('no active tab');
    this.target = t.id;
    return t;
  }

  async #exec(func, args = []) {
    const tab = await this.#tab();
    if (!/^(https?|file):/.test(tab.url || '')) throw new Error(`cannot access this page (${tab.url || 'unknown'}); navigate to a website first`);
    const [r] = await chrome.scripting.executeScript({ target: { tabId: tab.id }, func, args });
    if (r?.result?.error) throw new Error(r.result.error);
    return r?.result;
  }

  async #badge(text) {
    try {
      await this.#exec(pageBadge, [text]);
    } catch {}
  }

  async read(maxChars) {
    await this.#badge('reading');
    const r = await this.#exec(pageRead, [maxChars]);
    this.onActivity(`read ${r.url}`);
    return `URL: ${r.url}\nTitle: ${r.title}\n\nInteractive elements:\n${r.elements || '(none)'}\n\nPage text:\n${r.text}`;
  }
  async click(id) {
    await this.#badge('clicking');
    return this.#exec(pageClick, [id]);
  }
  async type(id, text, submit) {
    await this.#badge('typing');
    return this.#exec(pageType, [id, text, submit]);
  }
  async scroll(dir) {
    return this.#exec(pageScroll, [dir]);
  }
  async navigate(url) {
    const u = new URL(url, 'https://example.com');
    if (!/^https?:$/.test(u.protocol)) throw new Error('only http(s) URLs');
    const tab = await this.#tab();
    await chrome.tabs.update(tab.id, { url: u.href });
    await waitLoaded(tab.id);
    const t = await chrome.tabs.get(tab.id);
    return `Loaded ${t.url} — "${t.title}". Use tab_read to see it.`;
  }
  async back() {
    const tab = await this.#tab();
    await chrome.tabs.goBack(tab.id);
    await waitLoaded(tab.id);
    const t = await chrome.tabs.get(tab.id);
    return `Now at ${t.url}`;
  }
  async list() {
    const tabs = await chrome.tabs.query({ lastFocusedWindow: true });
    return tabs.map((t) => `${t.id}${t.id === this.target ? ' (current)' : ''}: ${t.title} — ${t.url}`).join('\n');
  }
  async open(url) {
    const u = new URL(url);
    if (!/^https?:$/.test(u.protocol)) throw new Error('only http(s) URLs');
    const t = await chrome.tabs.create({ url: u.href, active: true });
    this.target = t.id;
    await waitLoaded(t.id);
    return `Opened tab ${t.id}: ${u.href}`;
  }
  async switchTo(id) {
    const t = await chrome.tabs.update(id, { active: true });
    this.target = t.id;
    return `Current tab is now ${t.id}: ${t.title}`;
  }
  async clearBadge() {
    try {
      const tab = await this.#tab();
      if (/^(https?|file):/.test(tab.url || '')) await chrome.scripting.executeScript({ target: { tabId: tab.id }, func: () => document.getElementById('__tn_badge')?.remove() });
    } catch {}
  }
}

function waitLoaded(tabId, timeout = 20000) {
  return new Promise((resolve) => {
    const t = setTimeout(done, timeout);
    function done() {
      clearTimeout(t);
      chrome.tabs.onUpdated.removeListener(on);
      resolve();
    }
    function on(id, info) {
      if (id === tabId && info.status === 'complete') done();
    }
    chrome.tabs.onUpdated.addListener(on);
    chrome.tabs.get(tabId).then((tab) => tab.status === 'complete' && setTimeout(done, 300));
  });
}

// ---------------- in-page functions ----------------

function pageBadge(text) {
  let b = document.getElementById('__tn_badge');
  if (!b) {
    b = document.createElement('div');
    b.id = '__tn_badge';
    b.style.cssText = 'position:fixed;z-index:2147483647;right:12px;bottom:12px;padding:6px 10px;border-radius:8px;background:#111;color:#fff;font:12px/1.3 system-ui,sans-serif;box-shadow:0 2px 12px rgba(0,0,0,.3);pointer-events:none;opacity:.92';
    document.documentElement.appendChild(b);
    if (!window.__tnEsc) {
      window.__tnEsc = true;
      addEventListener('keydown', (e) => { if (e.key === 'Escape') try { chrome.runtime.sendMessage({ type: 'tn-stop' }); } catch {} }, true);
    }
  }
  b.textContent = `● TabNative agent is ${text} this page — Esc to stop`;
  clearTimeout(window.__tnBadgeT);
  window.__tnBadgeT = setTimeout(() => b.remove(), 15000);
}

function pageRead(maxChars) {
  const sel = 'a[href],button,input:not([type=hidden]),textarea,select,summary,[role=button],[role=link],[role=tab],[role=menuitem],[role=checkbox],[role=option],[contenteditable="true"],[onclick]';
  document.querySelectorAll('[data-tn-id]').forEach((e) => e.removeAttribute('data-tn-id'));
  const vis = (el) => {
    const r = el.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) return false;
    const s = getComputedStyle(el);
    return s.visibility !== 'hidden' && s.display !== 'none' && +s.opacity > 0.05;
  };
  const items = [];
  let id = 0;
  for (const el of document.querySelectorAll(sel)) {
    if (items.length >= 120) break;
    if (!vis(el)) continue;
    id++;
    el.setAttribute('data-tn-id', String(id));
    const tag = el.tagName.toLowerCase();
    const kind = tag === 'a' ? 'link' : tag === 'input' ? `input[${el.type || 'text'}]` : el.getAttribute('role') || tag;
    const label = (el.getAttribute('aria-label') || el.innerText || el.value || el.placeholder || el.title || el.name || el.alt || '').trim().replace(/\s+/g, ' ').slice(0, 80);
    const extra = tag === 'a' && el.href ? ` -> ${el.href.slice(0, 100)}` : el.value && tag !== 'button' ? ` value="${String(el.value).slice(0, 40)}"` : '';
    items.push(`[${id}] ${kind} "${label}"${extra}`);
  }
  const text = (document.body?.innerText || '').replace(/[ \t]+/g, ' ').replace(/\n\s*\n+/g, '\n\n').trim().slice(0, maxChars);
  return { url: location.href, title: document.title, text, elements: items.join('\n') };
}

function pageClick(id) {
  const el = document.querySelector(`[data-tn-id="${id}"]`);
  if (!el) return { error: `element [${id}] not found — call tab_read again to refresh element numbers` };
  el.scrollIntoView({ block: 'center', behavior: 'instant' });
  const o = el.style.outline;
  el.style.outline = '3px solid #f59e0b';
  setTimeout(() => (el.style.outline = o), 1200);
  const label = (el.innerText || el.value || el.getAttribute('aria-label') || '').trim().slice(0, 60);
  el.click();
  return `Clicked [${id}] "${label}"`;
}

function pageType(id, text, submit) {
  const el = document.querySelector(`[data-tn-id="${id}"]`);
  if (!el) return { error: `element [${id}] not found — call tab_read again` };
  el.scrollIntoView({ block: 'center', behavior: 'instant' });
  el.style.outline = '3px solid #f59e0b';
  setTimeout(() => (el.style.outline = ''), 1200);
  el.focus();
  if (el.isContentEditable) {
    el.textContent = text;
  } else {
    const proto = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : el.tagName === 'SELECT' ? HTMLSelectElement.prototype : HTMLInputElement.prototype;
    Object.getOwnPropertyDescriptor(proto, 'value').set.call(el, text);
  }
  el.dispatchEvent(new Event('input', { bubbles: true }));
  el.dispatchEvent(new Event('change', { bubbles: true }));
  if (submit) {
    const opts = { key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true };
    el.dispatchEvent(new KeyboardEvent('keydown', opts));
    el.dispatchEvent(new KeyboardEvent('keypress', opts));
    el.dispatchEvent(new KeyboardEvent('keyup', opts));
    if (el.form) el.form.requestSubmit ? el.form.requestSubmit() : el.form.submit();
  }
  return `Typed into [${id}]${submit ? ' and submitted' : ''}`;
}

function pageScroll(dir) {
  scrollBy({ top: dir * innerHeight * 0.8, behavior: 'instant' });
  const max = document.documentElement.scrollHeight - innerHeight;
  return `Scrolled ${dir > 0 ? 'down' : 'up'}; now at ${Math.round((scrollY / Math.max(1, max)) * 100)}% of the page`;
}
