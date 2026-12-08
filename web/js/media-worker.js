// Media worker: its own WASM core instance (separate 4 GB memory from the chat model) for
// turning attachments into something the agent can read — PDF text extraction in Rust, and
// image understanding with a local vision model.
import { instantiateCore } from './core.js';

let core = null;
const post = (m) => self.postMessage(m);

self.onmessage = async ({ data: m }) => {
  try {
    core ??= await instantiateCore(m.wasmUrl);
    switch (m.type) {
      case 'pdf': {
        const r = core.pdfText(new Uint8Array(await m.file.arrayBuffer()));
        if (r.ev === 'error') throw new Error(r.message);
        post({ id: m.id, result: r });
        break;
      }
      default:
        throw new Error('unknown request ' + m.type);
    }
  } catch (e) {
    post({ id: m.id, error: String(e?.message || e) });
  }
};
