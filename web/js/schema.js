// Canonical prompt, message, and tool-call schema shared by JS inference backends.
// Mirrors core/src/agent.rs so GGUF and WebLLM behave identically.

export function buildSystemPrompt({ system = '', tools = [], forceAnswer = false, think = false, nativeThink = false } = {}) {
  let s = system;
  if (think && !nativeThink) {
    s += '\n\nBefore answering or calling a tool, think step by step inside <think>...</think> tags.';
  }
  if (forceAnswer) {
    return s + '\n\nDo not call any tools. Answer the user directly using the information you already have.';
  }
  const active = tools.filter((t) => t.mode !== 'off');
  if (active.length) {
    s += '\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>';
    for (const t of active) {
      s += '\n' + JSON.stringify({
        type: 'function',
        function: { name: t.name, description: t.description, parameters: t.parameters },
      });
    }
    s += '\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>\n\nOnly call a tool when needed. Never echo "# Tools" or output JSON for greetings, identity questions, or general conversation—answer directly in plain text. Never repeat a tool call with identical arguments if you already have its result. Once you have enough information, reply directly to the user.';
  }
  return s;
}

export function stripThink(text) {
  return String(text || '')
    .replace(/<think>[\s\S]*?(?:<\/think>|$)/g, '')
    .replace(/^[\s\S]*?<\/think>/, '');
}

function callFromJson(raw) {
  const s = raw.trim().replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/, '').trim();
  try {
    const obj = JSON.parse(s);
    if (!obj || typeof obj.name !== 'string') return null;
    const rawArgs = 'arguments' in obj ? obj.arguments : ('parameters' in obj ? obj.parameters : undefined);
    if (rawArgs === undefined) return null;
    const args = typeof rawArgs === 'string'
      ? (() => { try { return JSON.parse(rawArgs); } catch { return { input: rawArgs }; } })()
      : (rawArgs ?? {});
    return [obj.name, args];
  } catch {
    return null;
  }
}

function findJsonObjectEnd(s, start) {
  let depth = 0;
  let inStr = false;
  let esc = false;
  for (let i = start; i < s.length; i++) {
    const ch = s[i];
    if (inStr) {
      if (esc) esc = false;
      else if (ch === '\\') esc = true;
      else if (ch === '"') inStr = false;
      continue;
    }
    if (ch === '"') inStr = true;
    else if (ch === '{') depth++;
    else if (ch === '}') {
      depth--;
      if (depth === 0) return i + 1;
    }
  }
  return -1;
}

export function parseToolCalls(text) {
  const clean = stripThink(text);
  const calls = [];
  let rest = clean;
  while (true) {
    const p = rest.indexOf('<tool_call>');
    if (p < 0) break;
    const after = rest.slice(p + 11);
    const end = after.indexOf('</tool_call>');
    const block = end >= 0 ? after.slice(0, end) : after;
    const parsed = callFromJson(block);
    if (parsed) calls.push(parsed);
    rest = end >= 0 ? after.slice(end + 12) : '';
  }
  if (!calls.length) {
    let i = 0;
    while (i < clean.length) {
      const at = clean.indexOf('{', i);
      if (at < 0) break;
      const end = findJsonObjectEnd(clean, at);
      if (end > at) {
        const parsed = callFromJson(clean.slice(at, end));
        if (parsed) {
          calls.push(parsed);
          i = end;
          continue;
        }
      }
      i = at + 1;
    }
  }
  return calls;
}

export function formatToolResponse(content, maxChars = 4000) {
  let text = typeof content === 'string' ? content : JSON.stringify(content ?? '');
  if (text.length > maxChars) {
    text = text.slice(0, maxChars) + '\n…[truncated]';
  }
  return { role: 'user', content: `<tool_response>\n${text}\n</tool_response>` };
}

export function trimHistory(msgs, systemText, maxTokens, ctxMax) {
  const budgetChars = Math.max(512, (ctxMax - Math.min(maxTokens, Math.floor(ctxMax / 2))) * 3);
  const totalChars = () => (systemText?.length || 0) + msgs.reduce((n, m) => n + (m.content?.length || 0) + 16, 0);
  let dropped = 0;
  while (totalChars() > budgetChars && msgs.length > 1) {
    msgs.shift();
    while (msgs.length > 1 && msgs[0].role !== 'user') msgs.shift();
    dropped++;
  }
  return dropped;
}
