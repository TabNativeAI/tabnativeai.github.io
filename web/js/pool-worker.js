// Helper thread for parallel WASM execution (shares linear memory with engine-worker).
self.onmessage = async ({ data: { module, memory, tid, tlsPtr, stackPtr } }) => {
  const instance = await WebAssembly.instantiate(module, {
    env: { memory, host_now: () => performance.now() },
  });
  if (stackPtr && instance.exports.__stack_pointer) {
    instance.exports.__stack_pointer.value = stackPtr;
  }
  if (tlsPtr && instance.exports.__wasm_init_tls) {
    instance.exports.__wasm_init_tls(tlsPtr);
  }
  self.postMessage({ ready: tid });
  instance.exports.tn_pool_worker(tid);
};
