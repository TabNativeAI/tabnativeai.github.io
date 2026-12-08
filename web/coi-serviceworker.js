/* Cross-origin isolation service worker for static hosts (e.g. GitHub Pages)
 * that cannot set COOP/COEP HTTP headers. Enables SharedArrayBuffer for WASM threads. */
if (typeof window === 'undefined') {
  self.addEventListener('install', () => self.skipWaiting());
  self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));
  self.addEventListener('fetch', (e) => {
    const req = e.request;
    if (req.cache === 'only-if-cached' && req.mode !== 'same-origin') return;
    if (new URL(req.url).origin !== self.location.origin) return;

    e.respondWith(
      fetch(req).then((res) => {
        if (res.status === 0) return res;
        const headers = new Headers(res.headers);
        headers.set('Cross-Origin-Opener-Policy', 'same-origin');
        headers.set('Cross-Origin-Embedder-Policy', 'credentialless');
        return new Response(res.body, {
          status: res.status,
          statusText: res.statusText,
          headers,
        });
      })
    );
  });
} else if (
  !window.crossOriginIsolated &&
  window.isSecureContext &&
  location.protocol !== 'chrome-extension:' &&
  'serviceWorker' in navigator
) {
  navigator.serviceWorker.register('coi-serviceworker.js').then((reg) => {
    if (reg.active && !navigator.serviceWorker.controller && !sessionStorage.getItem('coiReloaded')) {
      sessionStorage.setItem('coiReloaded', '1');
      location.reload();
      return;
    }
    navigator.serviceWorker.addEventListener('controllerchange', () => {
      if (!sessionStorage.getItem('coiReloaded')) {
        sessionStorage.setItem('coiReloaded', '1');
        location.reload();
      }
    });
  }).catch(() => {});
}
