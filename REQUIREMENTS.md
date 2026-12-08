# TabNative.ai — Requirements

Each requirement lists how it is implemented and how it was verified. "E2E" means
exercised in a real browser (the Claude desktop app's built-in Chromium browser) against
the running app with real models downloaded from Hugging Face.

## Functional requirements

| # | Requirement | Implementation | Verification |
|---|---|---|---|
| R1 | Local LLM agent that runs completely in the tab; also runs as a Chrome extension that controls the tab and sees its content | Rust/WASM inference engine in a Web Worker (`core/`, `web/js/engine-worker.js`). MV3 side-panel extension (`extension/`) adds tab tools via `chrome.scripting` (`web/js/tab-adapter.js`). | E2E web: multi-step tool tasks (calculator, Wikipedia). E2E extension code path: real app in extension mode with a `chrome.*` shim over a live page; every tab tool was run directly; a full autonomous page task is still unverified (see "Extension verification"). |
| R2 | Download LLMs from Hugging Face, preferring unaligned models; suggested models must work in the browser | Catalog of 7 GGUF models, 6 of them abliterated (`web/js/models.js`), all within the wasm32 memory limit and the supported arch/quant set. HF search + file listing. GGUF header inspection during download rejects unsupported files. | E2E: downloaded Qwen2.5-0.5B Q8_0 and Qwen2.5-1.5B Q4_K_M in the browser; both loaded and ran. HF search/listing returned repos and files. Inspection reported `qwen2 · supported`. |
| R3 | Mostly Rust compiled to WASM; minimize other languages | Engine, tokenizer, templates, sampler, agent loop, tool-call parsing, calculator and HTML→text are Rust. JS is limited to browser glue (UI, workers, OPFS, fetch, `chrome.*`). | Code review; `tn_core.wasm` exposes the whole agent via `tn_cmd`. |
| R4 | Minimize dependencies | Rust crate has **zero** dependencies (`core/Cargo.toml`). Web app has no npm packages and no build step. Build needs only `cargo`; serving needs any static server. | `Cargo.lock` lists only `tn-core`. |
| R5 | Agentic with minimal human attention | Agent loop runs prefill → generate → tool calls → continue until a final answer or `max_steps`. Blocked/unknown tools are reported back to the model, which continues. Auto-resume of downloads, auto-load of the downloaded/last model. Default policy *Auto* for all non-code tools. | E2E: "What is 17.5% of 2340" → calculator → answer, and Wikipedia lookup → summary, with no user input in between. |
| R6 | Easy control of agent capabilities | Capabilities tab: per-tool Auto/Ask/Off, presets (Full auto, Ask before actions, Read-only, All off), max steps. *Off* removes the tool from the prompt. | E2E: Read-only preset turned act/code tools off. A tool set to Off was absent from the raw prompt. Ask mode paused for Approve (ran) and Deny (model was told "denied by user"). |
| R7 | Debugging controls showing which tools/capabilities were called; transparency | Inline tool chips (args, result, status, duration). Live activity line. Log tab with filter, raw context, self-test, export, stats (context, cache, speed, memory). On-page badge and element highlighting in the extension. | E2E: chips and log entries for each call; raw context showed the exact ChatML prompt; export produced a JSON blob; self-test passed; badge and highlight appeared on the controlled page. |
| R8 | Easy to kill | **Stop** / Esc (after the current step). **Kill** / Shift+Esc terminates the worker and aborts in-flight tools. Extension: Alt+Shift+K global command, Esc on the controlled page. | E2E: Stop during a long essay returned to idle. Kill during generation terminated the worker; **Reload model** in the activity line restored it. |
| R9 | Control downloaded models | Library list with Load/Unload, Delete, Pause/Resume, progress and storage usage. | E2E: load/unload; delete removed the file from OPFS and the list. |
| R10 | Save downloaded models to disk | **Save to disk** streams the OPFS file to `showSaveFilePicker` (falls back to a download link). | E2E with a stubbed picker: all 531,068,800 bytes streamed and the stream closed. (The OS dialog itself needs a person.) |
| R11 | Load models from disk | **Open from disk** runs a local `.gguf` without copying. **Import** copies it into the library. | E2E via the real file-input handler with a `File`: Open loaded and ran the model; Import added a ready 531 MB library entry. |
| R12 | Resume model download after failure or tab reload | `dl-worker.js`: HTTP Range into a `.part` file with OPFS sync access handles, flushed every 8 MB, retries with exponential backoff (fatal on 401/403/404). Pending downloads auto-resume on load. | E2E: reloaded the tab mid-download (160 MB → resumed at 222 MB → 419 MB …) and paused/resumed to completion; the resumed file loaded correctly. |
| R13 | Minimalistic but intuitive UI | One header (model, state, Stop, Kill), five tabs, light/dark theme, empty-state hints, segmented Auto/Ask/Off controls. | E2E visual checks. |
| R14 | Verify all functionality end to end in the browser | See the verification column; performed with the built-in browser. | — |

## Additional requirements (from follow-up instructions)

| # | Requirement | How it is met |
|---|---|---|
| A1 | Models are downloaded inside the browser, not with local tools | All downloads go through `dl-worker.js` in the page. Nothing was fetched with curl; earlier local files were deleted. |
| A2 | All documentation in README.md and REQUIREMENTS.md | These two files are the only documentation. |
| A3 | Clean up downloaded files no longer needed | Removed local model files and installer scripts. Test imports were deleted through the app. The temporary extension test harness was removed after use. `.gitignore` excludes build output and `*.gguf`. |
| A4 | Unit tests with as high coverage as possible | 79 Rust unit tests across all modules (`core/src/tests/`), including kernel checks against reference dequantization for all 13 quant types, a full tiny-model forward pass against a naive reference, and tokenizer, template, agent-loop, engine and tool tests. `scripts/coverage.sh` reports LLVM coverage: 98.1% of lines, 96.7% of regions, 98.5% of functions. |
| A5 | SOLID, including dependency inversion | Rust: `Agent` depends on `LanguageModel`, `TextCodec` and `Clock` traits, with fakes in `testutil.rs`. JS: injected tool providers, adapters and inspectors; `app.js` is the single composition root. |

| A6 | File attachments | Text, HTML and PDF attach via button, drag-and-drop or paste. PDF text comes from Rust (`pdf.rs`, `inflate.rs`) in a separate media worker. Large files are read with the `read_attachment` tool. Verified e2e: question answered from an attached file; agent called `read_attachment` on its own for text past the limit; a real PDF attached and extracted. Known gaps: **images not supported yet** (vision model planned: SmolVLM-500M, SigLIP encoder in Rust, not finished); MacRoman-encoded PDF fonts show wrong accented characters; no OCR. |
| A7 | Heavier models | 3B–8B abliterated models up to 3.35 GB, made possible by the f16 KV cache, the memory-fit context and a fresh WASM instance per load. A storage-quota check runs before download. Unit-tested; a 3B download was started in the browser, but loading a heavy model has **not** been verified. |

## Non-functional requirements and limits

- **Privacy:** prompts, pages and outputs stay on the device. Network use is limited to
  Hugging Face (downloads/search) and web tools the user leaves enabled.
- **Memory:** wasm32 allows 4 GB. Models up to about 2.6 GB are offered; context defaults
  to 4096 tokens.
- **Performance:** single-threaded SIMD128. On an M1 with 0.5B Q8_0, about 39 tok/s prefill
  and 21 tok/s generation. This drops 3–6× when the tab or app is in the background,
  because the OS/browser lowers CPU priority.
- **Safety:** message content cannot inject special tokens. `run_js` is sandboxed and off
  by default. Tab tools only act on http(s) pages.

## Extension verification

Branded Chrome 137+ no longer accepts `--load-extension`, so the extension was verified by
running the real side-panel app (`index.html`, unchanged) in extension mode with a small
`chrome.tabs` / `chrome.scripting` / `chrome.runtime` shim. The shim targeted a live test
page in the same browser and was removed afterwards. Results:

- `tab_read` returned the URL, title, numbered interactive elements and text, and showed
  the on-page badge.
- `tab_type` (with submit) filled the search box and submitted the form, with the element
  highlighted.
- `tab_click` followed a link, `tab_back` returned, `tab_navigate` loaded a URL,
  `tab_scroll` and `tabs_list` worked.
- Errors were reported to the model (unknown element number, non-http URL).
- **Not yet verified:** a full autonomous agent task on a page. The 0.5B model picked the
  wrong tools (web search, an invented `tab_search`). Unknown-tool errors now list the
  available tools to help recovery. The 1.5B run was cut short. The extension has also
  not been loaded in real Chrome.

To check it in real Chrome, load `extension/` unpacked (see README). For page tasks, prefer
the 1.5B model.
