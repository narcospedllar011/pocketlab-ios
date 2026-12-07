# PocketLab: Air-Gapped Offline AI Research Reference for iOS

**Live iOS Safari PWA:** [https://pocketlab-ios.vercel.app/](https://pocketlab-ios.vercel.app/)  
**Bounty Target:** [POIDH Base #1405 — Build the BEST Offline AI Research App for iOS](https://poidh.xyz/base/bounty/1405)  
**Author:** Meridian Labs (MIT License)

![PocketLab Desktop & Comparative Synthesis Overview](https://pocketlab-ios.vercel.app/proof/og-1405.png)

## Why PocketLab Outperforms On-Device 1B Chat Models on iPhone

Small 1B-parameter autoregressive models running on phones (~10 tok/s) routinely hallucinate statutory citations, reverse drug/altitude protocols, drop exponents in physics bounds, and drain battery under continuous token generation.

**PocketLab** takes an architecture engineered specifically for **iOS 17/18 Safari (`apple-mobile-web-app-capable` standalone Home Screen PWA)** operating inside strict `<12 GB` RAM and `<50 GB` storage envelopes (total app + index + primary-source corpus footprint is **`<260 KB`**):

1. **Zero Network Calls After Install (`Cache-First` ServiceWorker):** `sw.js` precaches `./`, `./index.html`, `./tokens.css`, `./base.css`, `./styles.css`, `./corpus.js`, `./app.js`, and `./manifest.webmanifest` on first visit. Switching iPhone into **Airplane Mode** yields **0 outbound network requests**, **0 external font/CDN fetches**, and **0 telemetry**.
2. **Multi-Query Comparison & Protocol Decomposer:** Automatically detects comparative (`A vs B`), procedural, and analytical research prompts (e.g., *Riley v. California vs Carpenter cellphone location warrants*, *ChaCha20-Poly1305 vs AES-256-GCM on mobile silicon*, *HAPE vs HACE altitude treatment*, *LiFePO4 vs NMC sub-zero charging*), decomposes them into facet sub-queries, and fuses results via Reciprocal Rank Fusion (RRF).
3. **Field-Weighted BM25F + Character-Trigram Cosine Reranker (`<5 ms` on WebKit):** Weights passage IDs (`4.2x`), titles (`3.9x`), statutory/standard citations (`2.3x`), key operational rules (`2.5x`), and body text (`1.4x`), then reranks top candidates using character 3-gram cosine similarity to handle hyphenation, formulas (`Eb/N0`, `C55H104O6`, `LiFePO4`), and acronyms.
4. **Deterministic Quote-Span Grounding Verifier (`100% Verified Offline`):** Every synthesized answer sentence and operational bullet is verified character-for-character as an exact verbatim substring of its cited primary passage before display, paired with tappable `[1]..[k]` citation buttons that open the full primary-source reader sheet.
5. **On-Device IndexedDB Knowledge Pack Importer (`pocketlab-idb-v1`) + Opt-In WebGPU Toggle:** Import custom JSON or Markdown (`# Heading` + `- Bullet`) research packs straight into iOS Safari IndexedDB offline, with an opt-in local WebGPU capability probe that never initiates background weight downloads.

---

## Verified iPhone 15 Pro (`390x844 @3x`) Airplane-Mode Proof

![PocketLab iOS Airplane Mode Verification](https://pocketlab-ios.vercel.app/proof/pocketlab-ios-offline.png)

### Automated Offline Playwright Benchmark (`tests/test_pocketlab_offline.py`)

| Metric | Verified Result |
| --- | --- |
| Curated primary-source corpus | **188 passages** across 5 packs (Cryptography, Law, Medicine, Field Ops, Physics) |
| Total offline storage footprint | **~248 KB** (`<< 50 GB` ceiling; `< 35 MB` WebKit RAM `<< 12 GB` ceiling) |
| Benchmark accuracy (15 hard multi-domain queries) | **15 / 15 (`100.0%` Top-1 accuracy)** |
| Local retrieval + synthesis latency | **1.51 ms average** (`4.0 ms` max) |
| Quote-span grounding verification | **100% verbatim verified** (`0` ungrounded spans) |
| Network requests in Airplane Mode (`set_offline(True)`) | **0 requests** (including full offline `page.reload()`) |
| Console / runtime errors | **0 errors** |

---

## Install on Real iOS Hardware (Under 30 Seconds)

1. Open **[https://pocketlab-ios.vercel.app/](https://pocketlab-ios.vercel.app/)** in **Safari** on any iPhone or iPad (iOS 17/18+).
2. Tap **Share** -> **Add to Home Screen** -> **Add**.
3. Enable **Airplane Mode** (turn off both Wi-Fi and Cellular).
4. Launch **PocketLab** from your Home Screen and run any multi-entity comparison, statutory lookup, medical protocol, or custom IndexedDB pack import completely offline.

## Run & Reproduce Locally from Source

```bash
# 1. Serve the static PWA locally (zero build step, zero external dependencies)
python -m http.server 8080 --directory site

# 2. Run the full air-gapped Playwright verification suite (15 benchmark queries + IndexedDB + screenshots)
pip install playwright
python tests/test_pocketlab_offline.py
```

## Curated Knowledge Packs & Primary Sources

- **Cryptography & Systems Security (`44` passages):** IETF RFC 8446 (TLS 1.3), RFC 8439 (ChaCha20-Poly1305), RFC 9000 (QUIC), RFC 9106 (Argon2id), NIST FIPS 203/204/205 (ML-KEM, ML-DSA, SLH-DSA), EIP-4337, W3C WebCrypto.
- **Constitutional, Evidence & Tech Law (`44` passages):** U.S. Supreme Court holdings (*Riley v. California*, *Carpenter v. United States*, *Terry v. Ohio*, *Brady v. Maryland*, *Crawford v. Washington*), FRE, UCC, GDPR/CCPA technical duties.
- **Emergency, Clinical & Wilderness Medicine (`44` passages):** Wilderness Medical Society (WMS 2024 Hypothermia, Frostbite, HAPE/HACE, Heat Illness), CoTCCC 2024, ABA Burn CPG, WHO ORS, ATLS 10th Ed.
- **Field Operations, Power & Water (`12` passages):** EPA/WHO water disinfection & SODIS, Sandia BESS `LiFePO4` vs `NMC` thermal/sub-zero cutoffs, NEC 690.7 MPPT cold `Voc`, HF NVIS & Fresnel link budgets, celestial/magnetic navigation.
- **Physics, RF & Thermodynamics (`44` passages):** BIPM CODATA 2022 exact SI constants, optical-clock gravitational redshift, Shannon-Hartley `Eb/N0` limit, Carnot/Otto/Brayton cycles, Tsiolkovsky staging, Euler/Von Mises mechanics, Friis link budgets.

## License

Released under the [MIT License](./LICENSE) by **Meridian Labs**.
