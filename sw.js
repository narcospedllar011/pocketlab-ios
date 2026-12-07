/* PocketLab Offline ServiceWorker — Cache-First Air-Gapped Precache (Meridian Labs, MIT) */
const CACHE_NAME = "pocketlab-almanac-v1";
const PRECACHE_URLS = [
  "./",
  "./index.html",
  "./tokens.css",
  "./base.css",
  "./styles.css",
  "./corpus.js",
  "./app.js",
  "./manifest.webmanifest"
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches
      .open(CACHE_NAME)
      .then((cache) => cache.addAll(PRECACHE_URLS))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys.map((key) => (key !== CACHE_NAME ? caches.delete(key) : Promise.resolve()))
        )
      )
      .then(() => self.clients.claim())
      .then(() => self.clients.matchAll({ type: "window" }))
      .then((clients) => {
        for (const client of clients) {
          client.postMessage({
            type: "POCKETLAB_SW_READY",
            cache: CACHE_NAME,
            cachedAssets: PRECACHE_URLS.length
          });
        }
      })
  );
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;

  const url = new URL(req.url);
  if (url.origin !== self.location.origin) {
    return;
  }

  event.respondWith(
    (async () => {
      const cache = await caches.open(CACHE_NAME);

      // Exact match first
      const directHit = await cache.match(req, { ignoreSearch: false });
      if (directHit) return directHit;

      // Ignore URL query state (?q=...&domain=...&cite=...) for SPA shell & assets
      const cleanHit = await cache.match(req, { ignoreSearch: true });
      if (cleanHit) return cleanHit;

      if (req.mode === "navigate" || url.pathname === "/" || url.pathname.endsWith("/index.html")) {
        const indexFallback =
          (await cache.match("./index.html")) || (await cache.match("./"));
        if (indexFallback) return indexFallback;
      }

      const netRes = await fetch(req);
      if (netRes && netRes.ok) {
        cache.put(req, netRes.clone());
      }
      return netRes;
    })()
  );
});
