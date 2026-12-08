# TabNative.ai

A private AI agent that runs **entirely inside a browser tab**. The LLM inference engine,
tokenizer, chat templates, agent loop and native tools are written in Rust with zero
dependencies and compiled to a single ~380 KB WebAssembly module. Nothing leaves your
device except the model download from Hugging Face and the requests made by web tools you
enable.

It runs in two ways:

- **Web app**: open the page and chat with an agent that can use the calculator, memory,
  Wikipedia and web fetch.
- **Chrome extension (side panel)**: the same app, plus tools that **see and control the
  current tab** (read, click, type, scroll, navigate, open and switch tabs).

See [REQUIREMENTS.md](REQUIREMENTS.md) for the full requirement list, how each one is met,
and how it was verified.

---

## Quick start

Prerequisites: a Rust toolchain with the wasm target, plus Python 3 for the static server.

```bash
rustup target add wasm32-unknown-unknown
```

```bash
./scripts/build.sh
```

```bash
./scripts/serve.sh
```

Open <http://localhost:8080>. On first run the **Models** tab opens. Click **Download** on
the recommended model (Qwen2.5 0.5B abliterated, 506 MB). It downloads inside the browser
into the Origin Private File System (OPFS) and loads automatically when finished. On later
visits the last model loads automatically.

### Chrome extension

1. Run `./scripts/build.sh`. It assembles `extension/app/` from `web/`.
2. Open `chrome://extensions`, enable **Developer mode**, click **Load unpacked**, and pick the
   `extension/` folder.
3. Click the toolbar icon to open the side panel. Download or load a model there; the
   extension has its own OPFS storage.
4. Ask things like *"Summarize this page"* or *"Search this site for local LLMs"*.

---

## Using it

| Area | What you can do |
|---|---|
| **Header** | Current model (click to manage), live agent state, **■ Stop** (finish the current step, then stop), **✕ Kill** (terminate the engine immediately). |
| **Chat** | Attach text, HTML or PDF files with 📎, drag-and-drop or paste. The first part goes into the message and the agent pages through the rest with `read_attachment`. PDF text is extracted in Rust. Images are not supported yet. Give a task. The agent plans, calls tools, reads results and continues on its own until done (up to *max steps*). Every tool call appears inline as a chip with its arguments, result and duration. A live activity line shows what it is doing (reading prompt, writing, running a tool, waiting for approval). |
| **Models** | Library plus recommended models, with download / pause / resume progress, **Load / Unload**, **Save to disk**, **Delete**, **Open from disk** (run a `.gguf` without copying it), **Import** (copy a `.gguf` into the library), and Hugging Face search with per-file **Download**. Storage usage is shown at the top. |
| **Capabilities** | Every tool with **Auto / Ask / Off**. *Auto* runs without asking. *Ask* pauses for your Approve/Deny in the chat. *Off* removes the tool from the model's prompt entirely. Presets: *Full auto*, *Ask before actions*, *Read-only*, *All off*. Also sets max autonomous steps per task. |
| **Log** | Timestamped log of every model turn, tool call (args, result, status, duration) and control action (stop/kill). Filter, **Raw context** (the exact prompt the model sees, special tokens included), **Self-test** (verifies the WASM SIMD kernels), **Export** (JSON), **Clear**. Stats: context use, cached tokens, prefill/gen speed, memory. |
| **Settings** | System prompt, sampling (temperature, top-p/k, min-p, repeat penalty), max tokens, context size, page/tool result limits, prefill batch, Qwen3 thinking, auto-resume downloads, auto-load last model. Only values you change are stored. |

### Kill switches

- **Esc** stops the agent after the current step. **Shift+Esc** or **✕ Kill** terminates the
  engine Web Worker at once. In-flight tool calls are aborted and the worker restarts empty;
  click **Reload model** to continue.
- Extension: **Alt+Shift+K** kills from anywhere in Chrome. Pressing **Esc on the page** the
  agent is controlling stops it. While the agent works on a page, a badge on that page says
  so, and the element it clicks or types into is highlighted.

### Models

All suggested models were picked to fit in a 4 GB wasm32 address space with room for the
KV cache, use only architectures and quant types the engine implements, and are mostly
*abliterated* (uncensored) variants as requested:

| Model | Size | Notes |
|---|---|---|
| Qwen2.5 0.5B Instruct abliterated Q8_0 | 506 MB | **Recommended**: fast, reliable tool calls |
| Qwen2.5 0.5B Instruct abliterated Q4_K_M | 379 MB | Smallest |
| Qwen3 0.6B abliterated Q8_0 | 610 MB | Thinking mode (toggle in Settings) |
| Llama 3.2 1B Instruct abliterated Q4_K_M | 911 MB | |
| Qwen2.5 1.5B Instruct abliterated Q4_K_M | 940 MB | Best agent quality |
| Qwen3 1.7B abliterated Q4_K_M | 1.03 GB | Thinking mode |
| Qwen2.5 3B / Llama 3.2 3B abliterated Q4_K_M | 1.9 / 2.2 GB | Heavy |
| Qwen3 4B abliterated Q4_K_M | 2.5 GB | Heavy, thinking |
| Qwen2.5 7B / Llama 3.1 8B / Qwen3 8B abliterated Q2_K | 3.0–3.3 GB | Heavy, slow |
| SmolLM2 360M Instruct Q8_0 | 369 MB | Tiny, aligned |

Any other GGUF works if it is `llama`, `qwen2` or `qwen3` architecture, uses
Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q2_K–Q6_K/F16/BF16/F32 tensors, and is under ~3.35 GB. The KV cache is stored as f16, and the context is reduced automatically if memory is short. While a
download runs, its header is inspected and unsupported files are rejected early with the
reason.

Downloads use HTTP Range requests and write straight to OPFS. They survive network errors
(retry with backoff), tab reloads and browser restarts, and resume where they left off.

---

## Architecture

```
core/            Rust crate `tn-core` (no dependencies) → wasm32-unknown-unknown, C ABI
  gguf.rs        GGUF v2/v3 parser
  quant.rs       Quant formats + WASM SIMD128 int8 dot-product kernels
  model.rs       Transformer forward (llama/qwen2/qwen3: GQA, RoPE norm/neox, llama3 rope
                 scaling, QKV bias, q/k-norm, tied embeddings), batched prefill, KV cache
  tokenizer.rs   Byte-level BPE (llama3/qwen2/gpt2 pre-tokenizers) and SentencePiece
  chat.rs        Chat templates (ChatML, Llama 3, Zephyr, plain) + sampler
  agent.rs       Agent state machine: prefill → generate → tool calls → continue;
                 KV prefix reuse, context truncation, tool policy (auto/ask/off)
  tools.rs       Native tools: calculator, HTML→text
  inflate.rs     DEFLATE/zlib decoder
  pdf.rs         PDF text extraction (object streams, ToUnicode, forms)
  traits.rs      LanguageModel / TextCodec / Clock abstractions (dependency inversion)
  engine.rs      JSON command interface used by the FFI layer
  lib.rs         FFI exports (tn_alloc, tn_model_load, tn_cmd, …)
web/             The app (plain ES modules, no build step, no npm dependencies)
  js/app.js      Composition root: builds and wires all objects
  js/agent.js    AgentController: engine worker RPC, tool execution, approvals, stop/kill
  js/engine-worker.js  Owns the WASM instance; drives agent steps; terminate = hard kill
  js/dl-worker.js      Resumable downloader (Range + OPFS sync access handles)
  js/models.js   Model catalog, library state, HF search, disk save/import
  js/tools.js    ToolRegistry + tool providers (core, web, tab)
  js/tab-adapter.js    chrome.tabs/scripting adapter + in-page functions
  js/ui.js       Views (chat, models, capabilities, log, settings)
extension/       MV3 manifest + background service worker; app/ is generated by build.sh
scripts/         build.sh, serve.sh, coverage.sh
```

JavaScript is limited to what the browser requires: DOM/UI, Workers, OPFS, fetch and
`chrome.*` APIs. All compute-heavy and logic-heavy work happens in Rust: inference,
tokenization, templating, sampling, tool-call parsing, agent control flow, the calculator
and HTML extraction.

**SOLID / dependency inversion.** In Rust, `Agent` depends on the `LanguageModel`,
`TextCodec` and `Clock` traits, not on `Model` or `Tokenizer`, so it is unit-tested with
fakes. In JS, `ToolRegistry` knows only a tool interface; tool providers
(`coreTools`, `webTools`, `tabTools`) receive their dependencies (`native`, `memory`,
`tabs` adapter) by injection; `AgentController` receives the registry and a config
provider; `ModelManager` receives a header inspector. `app.js` is the only place where
concrete classes are created.

**Security notes.** Message content is tokenized without special-token parsing, so a web
page cannot inject `<|im_start|>` or `<tool_call>` control tokens. Tool results are
wrapped and size-limited. `run_js` runs in a sandboxed opaque-origin iframe with a 5 s
timeout and is off by default. Tab tools refuse non-http(s) pages and URLs.

---

## Development

```bash
cargo test -p tn-core
```

```bash
rustup component add llvm-tools-preview && ./scripts/coverage.sh
```

`coverage.sh` uses LLVM source-based coverage (no extra crates) and reports per-file line
and region coverage for the core.

Debugging from the browser console: `tn.agent`, `tn.models`, `tn.tools`, `tn.prefs`. For
example, `await tn.agent.cmd('bench', {prefill: 128, gen: 16})` benchmarks the loaded model
and `await tn.agent.cmd('context')` returns the raw prompt.

### Performance

Single-threaded WASM SIMD128. On an Apple M1 with the 0.5B Q8_0 model: about 39 tok/s
prompt processing and about 21 tok/s generation. The 1.5B Q4_K_M model runs at about a third
of that.

Browsers (and macOS) lower CPU priority for tabs and apps that are not in the foreground.
In a background tab or unfocused window the same work can be 3–6× slower. Keep the tab
visible, or use the extension side panel, for full speed.
