// Model library in the Origin Private File System (works in pages and workers).

export async function modelsDir() {
  const root = await navigator.storage.getDirectory();
  return root.getDirectoryHandle('models', { create: true });
}

export async function openModelFile(name) {
  const dir = await modelsDir();
  return (await dir.getFileHandle(name)).getFile();
}

/** List files: [{name, size, partial}] */
export async function listFiles() {
  const dir = await modelsDir();
  const out = [];
  for await (const [name, h] of dir.entries()) {
    if (h.kind !== 'file') continue;
    const f = await h.getFile();
    const partial = name.endsWith('.part');
    out.push({ name: partial ? name.slice(0, -5) : name, size: f.size, partial });
  }
  return out;
}

export async function removeFile(name) {
  const dir = await modelsDir();
  for (const n of [name, name + '.part']) {
    try {
      await dir.removeEntry(n);
    } catch {}
  }
}

export async function usage() {
  const e = await navigator.storage.estimate();
  const persisted = (await navigator.storage.persisted?.()) ?? false;
  return { used: e.usage ?? 0, quota: e.quota ?? 0, persisted };
}

/** Copy a File/Blob into the library (streams, so large files are fine). */
export async function importBlob(blob, name, onProgress) {
  const dir = await modelsDir();
  const fh = await dir.getFileHandle(name + '.part', { create: true });
  const w = await fh.createWritable();
  const reader = blob.stream().getReader();
  let off = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    await w.write(value);
    off += value.length;
    onProgress?.(off, blob.size);
  }
  await w.close();
  await fh.move(name);
}
