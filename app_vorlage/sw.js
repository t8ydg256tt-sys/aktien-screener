// Immer zuerst frische Daten laden; ohne (oder bei sehr langsamem) Netz den letzten Stand zeigen.
const CACHE = "aktien-v1";
const DATEIEN = ["./", "manifest.webmanifest", "icon-180.png", "icon-192.png", "icon-512.png"];
self.addEventListener("install", e => e.waitUntil(caches.open(CACHE).then(c => c.addAll(DATEIEN)).then(() => self.skipWaiting())));
self.addEventListener("activate", e => e.waitUntil(
  caches.keys().then(n => Promise.all(n.filter(x => x.startsWith("aktien-") && x !== CACHE).map(x => caches.delete(x)))).then(() => self.clients.claim())));
self.addEventListener("fetch", e => {
  const url = new URL(e.request.url);
  if (e.request.method !== "GET" || url.origin !== location.origin) return;
  const schluessel = e.request.mode === "navigate" ? "./" : e.request;
  const netz = fetch(e.request.mode === "navigate" ? new Request(url, {cache: "no-cache"}) : e.request).then(async r => {
    if (r.ok) await (await caches.open(CACHE)).put(schluessel, r.clone());
    return r;
  });
  e.waitUntil(netz.catch(() => {}));
  e.respondWith((async () => {
    const alt = await caches.match(schluessel);
    if (!alt) return netz;
    const warte = new Promise(f => setTimeout(() => f(alt), 8000));
    return Promise.race([netz.then(r => r.ok ? r : alt, () => alt), warte]);
  })());
});
