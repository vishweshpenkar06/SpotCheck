"use strict";
(function () {
  const $ = (id) => document.getElementById(id);
  const TOKEN = document.querySelector('meta[name="live-token"]').content;
  const state = { live: false, frozen: false, source: null, lastAction: null, version: null, recording: false, busy: false, demo: false, autoTimer: null, hasDet: false };

  function clearAuto() {
    if (state.autoTimer) { clearTimeout(state.autoTimer); state.autoTimer = null; }
  }
  function scheduleAuto(ms) {
    clearAuto();
    state.autoTimer = setTimeout(autoStep, ms);
  }
  function autoStep() {
    if (!state.demo) return;
    if (state.frozen) { resume(); return; }
    if (state.live && !state.busy && !state.frozen && state.hasDet) { freeze(); return; }
    scheduleAuto(700);
  }

  function headers(extra) {
    return Object.assign({ "X-Live-Token": TOKEN }, extra || {});
  }
  function toast(msg) {
    const t = $("toast");
    t.textContent = msg;
    clearTimeout(toast._t);
    toast._t = setTimeout(() => { t.textContent = ""; }, 4000);
  }
  async function api(path, opts) {
    opts = opts || {};
    const merged = Object.assign({}, opts, { headers: headers(opts.headers) });
    const res = await fetch(path, merged);
    let data = null;
    try { data = await res.json(); } catch (e) { data = null; }
    if (!res.ok) {
      const code = (data && (data.error_code || data.detail)) || ("HTTP " + res.status);
      const err = new Error(String(code));
      err.status = res.status;
      throw err;
    }
    return data;
  }

  // ---------------- stage helpers
  function showCard(title, sub, opts) {
    opts = opts || {};
    $("stage-card").hidden = false;
    $("stage-title").textContent = title;
    $("stage-sub").textContent = sub || "";
    $("spinner").hidden = !opts.spinner;
    $("btn-retry").hidden = !opts.retry;
    $("stream").hidden = true;
    $("frozen").hidden = true;
    $("telemetry").hidden = true;
  }
  function hideCard() { $("stage-card").hidden = true; }
  function attachStream() {
    const sid = state.source && state.source.source_id;
    if (!sid) return;
    $("frozen").hidden = true;
    $("stream").hidden = false;
    $("stream").src = "/live.mjpeg?sid=" + encodeURIComponent(sid) + "&t=" + Date.now();
    hideCard();
    $("telemetry").hidden = false;
  }
  function detachStream() {
    $("stream").hidden = true;
    $("stream").removeAttribute("src");
    $("telemetry").hidden = true;
  }
  function setButtons() {
    $("btn-freeze").disabled = !(state.live && !state.frozen) || state.busy;
    $("btn-resume").disabled = !state.frozen;
    $("btn-snapshot").disabled = !(state.live || state.frozen);
    $("btn-record").disabled = !state.live;
    $("btn-stop").disabled = !state.live && !state.frozen;
  }
  function setPill(id, text, cls) {
    const el = $(id);
    el.textContent = text;
    el.className = "pill" + (cls ? " " + cls : "");
  }

  // ---------------- sources
  async function startSource(kind, value) {
    clearAuto();
    state.lastAction = { kind, value };
    state.demo = (kind === "demo");
    state.hasDet = false;
    state.frozen = false;
    state.busy = true;
    setButtons();
    showCard(
      kind === "demo" ? "Starting demo…" : "Connecting…",
      kind === "demo" ? "Loading models and demo clip (first load can take ~10 s)…" : "Opening " + (kind === "webcam" ? "webcam" : kind === "file" ? "video file" : "stream") + " (timeout 8 s)",
      { spinner: true }
    );
    setPill("pill-state", "Connecting", "");
    try {
      const body = { kind };
      if (kind === "file") body.value = value;
      if (kind === "stream") body.value = value;
      const data = await api("/live/source", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      state.source = data;
      state.live = true;
      state.frozen = false;
      state.busy = false;
      attachStream();
      setPill("pill-state", "Live", "live");
      setButtons();
      $("review-idle").hidden = false;
      $("review-result").hidden = true;
      $("review-loading").hidden = true;
      if (state.demo) scheduleAuto(3500);
    } catch (e) {
      state.live = false;
      state.busy = false;
      showCard("Stream unreachable", "Check the source and try again. (" + String(e.message) + ")", { retry: true });
      setPill("pill-state", "Error", "error");
      setButtons();
    }
  }

  async function uploadFile(file) {
    showCard("Uploading video…", file.name, { spinner: true });
    try {
      const fd = new FormData();
      fd.append("file", file, file.name);
      const res = await fetch("/live/upload", { method: "POST", headers: headers(), body: fd });
      const data = await res.json().catch(() => null);
      if (!res.ok) throw new Error((data && (data.error_code || data.detail)) || "upload_failed");
      await startSource("file", data.file_id);
    } catch (e) {
      state.busy = false;
      showCard("Could not use this file", String(e.message), { retry: false });
      setButtons();
    }
  }

  // ---------------- review rendering
  function renderResult(data) {
    const results = data.results || [];
    const r = results[0] || { status: "NO_LEOPARD", candidates: [] };
    const banner = $("res-banner");
    const cands = $("res-cands");
    cands.innerHTML = "";
    $("res-match").hidden = true;
    $("res-match-img").removeAttribute("src");
    $("res-note").textContent = r.message || "";
    const st = r.status;
    banner.className = "banner " + (st === "OK" ? "ok" : st === "UNKNOWN" ? "unknown" : "info");
    if (st === "OK") banner.textContent = "✓ MATCH CANDIDATE — top-3 gallery candidates (review before relying on it)";
    else if (st === "UNKNOWN") banner.textContent = "? UNKNOWN — no confident match";
    else if (st === "NO_LEOPARD") banner.textContent = "No leopard detected in the frame";
    else banner.textContent = "Low-quality detection — no reliable identification";

    const meta = $("res-meta");
    meta.innerHTML = "";
    const addMeta = (k, v) => {
      const d = document.createElement("div");
      d.textContent = k + ": " + v;
      meta.appendChild(d);
    };
    addMeta("model", r.model_version || (state.version && state.version.model_version) || "—");
    if (r.unknown_threshold !== null && r.unknown_threshold !== undefined) addMeta("threshold τ", Number(r.unknown_threshold).toFixed(3));
    if (r.timings_ms && r.timings_ms.total !== undefined) addMeta("total", Number(r.timings_ms.total).toFixed(0) + " ms");
    addMeta("detections", String((data.detections || []).length));
    if (r.viewpoint) addMeta("viewpoint", r.viewpoint);

    const list = (r.candidates || []).slice(0, 3);
    if (list.length > 0) {
      if (st === "UNKNOWN") {
        const h = document.createElement("li");
        h.className = "muted small";
        h.textContent = "Nearest gallery matches — not an identification:";
        cands.appendChild(h);
      }
      list.forEach((c, i) => {
        const li = document.createElement("li");
        li.className = "cand " + (st === "OK" ? "ok" : "unknown") + (st === "UNKNOWN" ? " demoted" : "");
        const top = document.createElement("div");
        top.className = "cand-top";
        const left = document.createElement("span");
        left.textContent = "#" + (i + 1) + "  " + c.individual_id;
        const right = document.createElement("span");
        right.textContent = (Number(c.confidence) * 100).toFixed(1) + "%";
        top.appendChild(left); top.appendChild(right);
        const bar = document.createElement("div");
        bar.className = "cand-bar";
        const fill = document.createElement("span");
        fill.style.width = Math.max(2, Math.min(100, Number(c.confidence) * 100)) + "%";
        bar.appendChild(fill);
        const sm = document.createElement("div");
        sm.className = "muted small";
        sm.textContent = "cosine score " + Number(c.score).toFixed(3) + " · calibrated confidence";
        li.appendChild(top); li.appendChild(bar); li.appendChild(sm);
        cands.appendChild(li);
      });
    }
    if (r.match_view_png_base64) {
      $("res-match").hidden = false;
      $("res-match-img").src = "data:image/png;base64," + r.match_view_png_base64;
    }
    $("review-idle").hidden = true;
    $("review-loading").hidden = true;
    $("review-result").hidden = false;
    $("review-when").textContent = data.frozen_at ? "frozen " + String(data.frozen_at).slice(-8) : "";
  }

  // ---------------- transport actions
  async function freeze() {
    if (!state.live || state.frozen || state.busy) return;
    state.busy = true;
    setButtons();
    $("review-idle").hidden = true;
    $("review-result").hidden = true;
    $("review-loading").hidden = false;
    $("review-when").textContent = "";
    try {
      const data = await api("/live/freeze", { method: "POST" });
      state.busy = false;
      state.frozen = true;
      detachStream();
      $("frozen").src = "data:image/png;base64," + data.image_base64;
      $("frozen").hidden = false;
      hideCard();
      renderResult(data);
      setPill("pill-state", "Frozen", "unknown");
      setButtons();
      if (state.demo) {
        const primary = (data.results || [])[0];
        if (primary && primary.status === "NO_LEOPARD") scheduleAuto(1500);
        else scheduleAuto(6500);
      }
    } catch (e) {
      state.busy = false;
      $("review-loading").hidden = true;
      $("review-idle").hidden = false;
      toast("Freeze failed: " + String(e.message));
      setButtons();
    }
  }

  async function resume() {
    if (!state.frozen) return;
    try { await api("/live/resume", { method: "POST" }); } catch (e) { /* ignore */ }
    state.frozen = false;
    state.hasDet = false;
    $("frozen").hidden = true;
    attachStream();
    setPill("pill-state", "Live", "live");
    setButtons();
    if (state.demo) scheduleAuto(3000);
  }

  async function snapshot() {
    try {
      const data = await api("/live/snapshot", { method: "POST" });
      toast("Saved: " + String(data.path).split("/").slice(-1)[0]);
    } catch (e) {
      toast("Snapshot failed: " + String(e.message));
    }
  }

  async function toggleRecord() {
    try {
      const data = await api("/live/record", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ on: !state.recording }) });
      state.recording = !!data.recording;
      $("btn-record").textContent = state.recording ? "Stop recording" : "Record video";
      $("tele-rec").hidden = !state.recording;
      toast(state.recording ? "Recording annotated video to outputs/" : "Recording stopped");
    } catch (e) {
      toast("Record failed: " + String(e.message));
    }
  }

  async function stop() {
    clearAuto();
    state.demo = false;
    try { await api("/live/stop", { method: "POST" }); } catch (e) { /* ignore */ }
    state.live = false;
    state.frozen = false;
    state.source = null;
    state.recording = false;
    $("btn-record").textContent = "Record video";
    $("tele-rec").hidden = true;
    detachStream();
    showCard("Choose a source to begin", "Webcam, a video file, or a stream URL from a camera you control.");
    setPill("pill-state", "Idle", "");
    setPill("pill-dets", "No leopard detected", "");
    setButtons();
  }

  // ---------------- status polling
  async function poll() {
    try {
      const s = await (await fetch("/live/status")).json();
      const streamTxt = s.state + (s.source_kind ? " · " + s.source_kind : "") + (s.fps ? " · " + s.fps + " FPS" : "");
      $("foot-stream").textContent = "stream: " + streamTxt;
      if (s.state === "live" && !state.frozen) {
        $("tele-fps").textContent = (s.fps || 0).toFixed(1) + " FPS";
        if (s.n_detections > 0) { state.hasDet = true; setPill("pill-dets", "Live · " + s.n_detections + " leopard" + (s.n_detections > 1 ? "s" : ""), "live"); }
        else setPill("pill-dets", "Live · No leopard detected", "");
      }
      if (s.state === "error" && state.live) {
        state.live = false;
        detachStream();
        showCard("Stream error", "The source stopped or is unreachable. (" + (s.error || "error") + ")", { retry: true });
        setPill("pill-state", "Error", "error");
        setButtons();
      }
    } catch (e) { /* server restarting */ }
  }

  // ---------------- init
  function init() {
    $("btn-demo").addEventListener("click", () => startSource("demo"));
    $("btn-webcam").addEventListener("click", () => startSource("webcam"));
    $("btn-stream").addEventListener("click", () => {
      const v = $("stream-url").value.trim();
      if (!v) { toast("Enter a stream URL"); return; }
      $("stream-url").value = "";
      startSource("stream", v);
    });
    $("stream-url").addEventListener("keydown", (e) => { if (e.key === "Enter") $("btn-stream").click(); });
    $("file-input").addEventListener("change", (e) => { const f = e.target.files[0]; if (f) uploadFile(f); e.target.value = ""; });
    $("btn-stop").addEventListener("click", stop);
    $("btn-freeze").addEventListener("click", freeze);
    $("btn-resume").addEventListener("click", resume);
    $("btn-snapshot").addEventListener("click", snapshot);
    $("btn-record").addEventListener("click", toggleRecord);
    $("btn-retry").addEventListener("click", () => { if (state.lastAction) startSource(state.lastAction.kind, state.lastAction.value); });
    document.addEventListener("keydown", (e) => {
      const tag = (e.target && e.target.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA" || e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.key === "f" || e.key === "F") { e.preventDefault(); freeze(); }
      else if (e.key === "r" || e.key === "R") { e.preventDefault(); resume(); }
      else if (e.key === "s" || e.key === "S") { e.preventDefault(); snapshot(); }
    });
    fetch("/version").then((r) => r.json()).then((v) => {
      state.version = v;
      $("foot-version").textContent = "model: " + (v.model_version || "—") + " · config " + String(v.config_hash || "").slice(7, 15);
    }).catch(() => {});
    poll();
    setInterval(poll, 1000);
    setButtons();
    // auto-adopt a running stream, otherwise auto-play the demo clip ("thinking and all")
    fetch("/live/status").then((r) => r.json()).then((s) => {
      if (s.state === "live" && s.source_id) {
        state.live = true;
        state.source = { source_id: s.source_id };
        state.demo = s.source_name === "Demo clip";
        attachStream();
        setPill("pill-state", "Live", "live");
        setButtons();
        if (state.demo) scheduleAuto(2500);
      } else if (s.state === "idle" && !state.live) {
        startSource("demo");
      }
    }).catch(() => { startSource("demo"); });
  }
  document.addEventListener("DOMContentLoaded", init);
})();
