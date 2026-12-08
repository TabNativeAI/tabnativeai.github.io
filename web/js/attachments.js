// File attachments for the chat. Files are read locally (never uploaded) and kept for the
// current chat so the agent can page through large ones with the read_attachment tool.
// `toText(name, html)` is injected (the app passes the Rust html_to_text tool).

const MAX_FILE_BYTES = 10 * 1024 * 1024;
const HTML_RE = /\.(html?|xhtml)$/i;

export class Attachments {
  #files = new Map(); // name -> { name, size, text }
  #pending = []; // names to send with the next message

  constructor({ htmlToText, pdfToText } = {}) {
    this.htmlToText = htmlToText ?? (async (h) => h);
    this.pdfToText = pdfToText; // async (File) => { text, pages }
  }

  /** Read a File; throws a user-facing Error for unsupported input. Returns the stored name. */
  async add(file) {
    if (/^image\//.test(file.type)) throw new Error(`${file.name}: images need a vision model, which isn't supported yet`);
    if (file.size > MAX_FILE_BYTES) throw new Error(`${file.name}: too large (max 10 MB)`);
    const head = new Uint8Array(await file.slice(0, 4096).arrayBuffer());
    let text;
    if (String.fromCharCode(...head.slice(0, 1024)).includes('%PDF') && this.pdfToText) {
      const r = await this.pdfToText(file);
      text = r.text;
      if (!text.replace(/\[Page \d+\]/g, '').trim()) throw new Error(`${file.name}: no text layer found (scanned PDF?) — OCR isn't supported yet`);
    } else if (head.includes(0)) {
      throw new Error(`${file.name}: binary files (Office, archives…) aren't supported — use text or PDF`);
    } else {
      text = await file.text();
      if (HTML_RE.test(file.name) || /html/.test(file.type)) text = await this.htmlToText(text);
    }
    const name = file.name || 'file.txt'; // same name again replaces the earlier version
    this.#files.set(name, { name, size: file.size, text });
    if (!this.#pending.includes(name)) this.#pending.push(name);
    return name;
  }
  get pending() {
    return this.#pending.map((n) => this.#files.get(n));
  }
  remove(name) {
    this.#pending = this.#pending.filter((n) => n !== name);
    this.#files.delete(name);
  }
  clear() {
    this.#files.clear();
    this.#pending = [];
  }
  names() {
    return [...this.#files.keys()];
  }

  /** Text appended to the user's message for the pending files; clears the pending list. */
  takePrompt(maxChars) {
    const files = this.pending;
    this.#pending = [];
    if (!files.length) return '';
    const per = Math.max(500, Math.floor(maxChars / files.length));
    return files
      .map((f) => {
        const body = f.text.slice(0, per);
        const rest = f.text.length - body.length;
        const more = rest > 0 ? `\n[… ${rest} more characters not shown. Call read_attachment with name "${f.name}" and offset ${body.length} to read more.]` : '';
        return `\n\n[Attached file: ${f.name} — ${f.text.length} characters]\n${body}${more}`;
      })
      .join('');
  }

  /** A chunk of an attached file, for the read_attachment tool. */
  read(name, offset, len) {
    const f = this.#files.get(name) ?? [...this.#files.values()].find((x) => x.name.toLowerCase() === String(name).toLowerCase());
    if (!f) throw new Error(`no attachment named "${name}". Attached: ${this.names().join(', ') || '(none)'}`);
    const o = Math.max(0, Math.min(f.text.length, Math.floor(+offset || 0)));
    const chunk = f.text.slice(o, o + len);
    const end = o + chunk.length;
    return `${f.name} [characters ${o}–${end} of ${f.text.length}]\n${chunk}${end < f.text.length ? `\n[… continue with offset ${end}]` : '\n[end of file]'}`;
  }
}
