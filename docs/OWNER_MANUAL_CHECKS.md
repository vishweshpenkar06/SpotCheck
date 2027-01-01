# Owner manual checks (things only a human with the device can verify)

The automated build/tests cover headless flows with a **synthetic clip** (D2 `No_ID` stills) and a **fake capture** for CI.
Please verify once on your laptop:

1. **Webcam live screen**: `make live` → open http://127.0.0.1:8000/live → click **Webcam** → allow browser/OS camera access if asked.
   Expect: live annotated feed (boxes if a leopard-like animal is in view — a normal webcam won't show a leopard; that's fine),
   timestamp + FPS visible, Freeze & Identify works, Resume returns to live, Snapshot writes a file under `outputs/`.
2. **RTSP / HTTP stream** (your own camera only): paste URL into the masked Stream URL field → Connect. Credentials are sent once in the
   request body and never logged; status bar shows only `rtsp://host`.
3. **Gradio upload demo**: `make demo` → open http://127.0.0.1:7860 → upload a D1 val image or a degraded preset.
4. **Record annotated video**: in live screen, press **Record video** while the feed is live; press again to stop; check the MP4 under `outputs/`.
5. **Demo video** (for launch): follow `docs/LAUNCH_PACK.md` shot list.
6. **Licence read**: read `DATA_LICENSES.md` and `THIRD_PARTY_NOTICES.md` once before making the repo public.
7. **Explain-it-back**: read `docs/HOW_IT_WORKS.md` aloud and note sentences you cannot explain; ask the agent to rewrite them.

If a webcam or RTSP check fails, capture the terminal error and file an issue/ask the agent — the automated tests cannot reproduce camera hardware faults.
