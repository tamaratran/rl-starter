import { createRenderer } from "./renderer.js";

const $ = (id) => document.getElementById(id);
let drawCabScene;

// --- Episode state & UI wiring ---
const state = {
  id: null,
  calls: 0,
  done: false,
  busy: false,
  playing: false,
  replay: null,
  replayIndex: 0,
  pose: null,
  glance: 0,
  showObs: false,
  animCancel: null,
};

function syncUi() {
  const locked = !state.id || state.busy || state.playing || state.done;
  for (const id of ["steer", "speed", "duration", "brake", "send"]) $(id).disabled = locked;
  $("case").disabled = state.busy || state.playing;
  $("seed").disabled = state.busy || state.playing;
  $("reset").disabled = $("retry").disabled = state.busy;
  $("play").disabled = !state.replay || state.done || (state.busy && !state.playing);
  $("play").textContent = state.playing ? "Ⅱ Pause" : "▶ Play reference";
  $("view-toggle").textContent = state.showObs ? "View: Gym Obs" : "View: 3D Live";
  $("cab-canvas").hidden = state.showObs;
  $("obs-frame").hidden = !state.showObs;
}

function showValues() {
  const st = Number($("steer").value);
  const sp = Number($("speed").value);
  $("steer-out").value = `${st > 0 ? "+" : ""}${st}°`;
  $("speed-out").value = `${sp.toFixed(1)} m/s`;
}

function renderCurrent() {
  if (state.pose && !state.showObs) drawCabScene(state.pose, state.glance);
}

function animateTrace(trace) {
  if (state.animCancel) state.animCancel();
  return new Promise((resolve) => {
    if (!trace || trace.length <= 1 || state.showObs) {
      if (trace && trace.length) state.pose = trace[trace.length - 1];
      renderCurrent();
      resolve();
      return;
    }
    let cancelled = false;
    state.animCancel = () => { cancelled = true; };
    const start = performance.now();
    const totalMs = Math.min(900, Math.max(180, (trace.length - 1) * 24));
    const tick = (now) => {
      if (cancelled) { resolve(); return; }
      const frac = Math.min(1, (now - start) / totalMs);
      const idx = Math.min(trace.length - 1, Math.floor(frac * (trace.length - 1)));
      state.pose = trace[idx];
      renderCurrent();
      if (frac < 1) requestAnimationFrame(tick);
      else {
        state.pose = trace[trace.length - 1];
        renderCurrent();
        state.animCancel = null;
        resolve();
      }
    };
    requestAnimationFrame(tick);
  });
}

async function api(url, body) {
  const init = body === undefined
    ? {}
    : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const res = await fetch(url, init);
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(typeof err.detail === "string" ? err.detail : `Request failed (${res.status})`);
  }
  return res.json();
}

function applyPacket(data) {
  state.calls = data.calls;
  state.done = data.reason !== "driving";
  $("obs-frame").src = data.image;
  $("clock").textContent = `${data.elapsed.toFixed(1)} s`;
  $("count").textContent = String(data.calls);
  const contact = data.reason.startsWith("contact: ");
  const label = contact ? "Crashed" : data.success ? "Parked" : state.done ? "Ended" : "Live";
  $("status").textContent = label;
  $("status").dataset.state = state.done && !data.success ? "failed" : "live";
  $("score").textContent = state.done ? (data.success ? "1 / 1" : "0 / 1") : "—";
  $("outcome").hidden = !state.done;
  $("outcome").dataset.success = String(Boolean(data.success));
  if (state.done) {
    $("verdict").textContent = contact
      ? `Crashed into ${data.reason.slice("contact: ".length)}.`
      : data.success
        ? "Parked safely in Receiving Bay 01."
        : `Run ended — ${data.reason}.`;
  }
}

function appendHistory(action, data) {
  if (data.calls === 1) $("history").replaceChildren();
  const row = document.createElement("div");
  row.className = "history-item";
  row.innerHTML = `<span>#${data.calls} · steer ${action.steer_deg.toFixed(0)}°, ${action.speed_mps.toFixed(1)} m/s, ${action.seconds.toFixed(2)} s</span><span>${data.reason}</span>`;
  $("history").prepend(row);
}

async function resetEpisode() {
  state.playing = false;
  if (state.animCancel) state.animCancel();
  state.busy = true;
  state.glance = 0;
  $("note").textContent = "";
  $("status").textContent = "Loading";
  $("history").innerHTML = '<p class="empty">No drive calls yet.</p>';
  syncUi();
  const caseName = $("case").value;
  const seed = Math.max(0, Number($("seed").value) || 0);
  try {
    const [ep, rep] = await Promise.all([
      api("./api/episodes", { case: caseName, seed }),
      api(`./api/replays/${caseName}/${seed}`),
    ]);
    state.id = ep.id;
    state.replay = rep.reference;
    state.replayIndex = 0;
    state.pose = ep.pose;
    applyPacket(ep);
    renderCurrent();
  } catch (err) {
    $("note").textContent = err.message;
  } finally {
    state.busy = false;
    syncUi();
  }
}

async function sendDrive(action) {
  state.busy = true;
  $("note").textContent = "";
  syncUi();
  try {
    const res = await api(`./api/episodes/${state.id}/drive`, { ...action, revision: state.calls });
    await animateTrace(res.trace);
    applyPacket(res);
    appendHistory(action, res);
    return res;
  } catch (err) {
    state.playing = false;
    $("note").textContent = err.message;
    return null;
  } finally {
    state.busy = false;
    syncUi();
  }
}

async function playReference() {
  if (state.playing) {
    state.playing = false;
    syncUi();
    return;
  }
  if (!state.replay || state.done) return;
  if (state.calls > 0 && state.replayIndex === 0) {
    await resetEpisode();
    if (!state.id || !state.replay) return;
  }
  state.playing = true;
  syncUi();
  while (state.playing && !state.done && state.replayIndex < state.replay.actions.length) {
    const act = state.replay.actions[state.replayIndex++];
    $("steer").value = Math.round(act.steer_deg);
    $("speed").value = Number(act.speed_mps.toFixed(1));
    showValues();
    const res = await sendDrive(act);
    if (!res) break;
  }
  state.playing = false;
  syncUi();
}

$("steer").addEventListener("input", showValues);
$("speed").addEventListener("input", showValues);
$("brake").addEventListener("click", () => { $("speed").value = "0"; showValues(); });
$("send").addEventListener("click", () => {
  state.replayIndex = 0;
  sendDrive({
    steer_deg: Number($("steer").value),
    speed_mps: Number($("speed").value),
    seconds: Number($("duration").value),
  });
});
$("play").addEventListener("click", playReference);
$("reset").addEventListener("click", resetEpisode);
$("retry").addEventListener("click", resetEpisode);
$("case").addEventListener("change", resetEpisode);
$("seed").addEventListener("change", resetEpisode);
$("view-toggle").addEventListener("click", () => {
  state.showObs = !state.showObs;
  syncUi();
  renderCurrent();
});

// Mouse drag on windshield to glance left/right inside the cab.
let dragging = false;
let dragStartX = 0;
let dragBaseGlance = 0;
$("cab-canvas").addEventListener("pointerdown", (e) => {
  dragging = true;
  dragStartX = e.clientX;
  dragBaseGlance = state.glance;
});
window.addEventListener("pointermove", (e) => {
  if (!dragging) return;
  state.glance = Math.max(-0.38, Math.min(0.38, dragBaseGlance - (e.clientX - dragStartX) * 0.002));
  renderCurrent();
});
window.addEventListener("pointerup", () => { dragging = false; });

// Keyboard controls.
window.addEventListener("keydown", (e) => {
  if (e.target && e.target.closest("input, select, textarea, button, a")) return;
  if (e.key === "ArrowLeft" || e.key === "a" || e.key === "A") {
    $("steer").value = String(Math.min(32, Number($("steer").value) + 4));
    showValues(); e.preventDefault();
  } else if (e.key === "ArrowRight" || e.key === "d" || e.key === "D") {
    $("steer").value = String(Math.max(-32, Number($("steer").value) - 4));
    showValues(); e.preventDefault();
  } else if (e.key === "ArrowUp" || e.key === "w" || e.key === "W") {
    $("speed").value = String(Math.min(2, +(Number($("speed").value) + 0.5).toFixed(1)));
    showValues(); e.preventDefault();
  } else if (e.key === "ArrowDown" || e.key === "s" || e.key === "S") {
    $("speed").value = String(Math.max(-2, +(Number($("speed").value) - 0.5).toFixed(1)));
    showValues(); e.preventDefault();
  } else if (e.key === " ") {
    $("speed").value = "0"; showValues(); e.preventDefault();
  } else if (e.key === "Enter" && !$("send").disabled) {
    $("send").click(); e.preventDefault();
  } else if (e.key === "q" || e.key === "Q") {
    state.glance = Math.min(0.38, state.glance + 0.12); renderCurrent();
  } else if (e.key === "e" || e.key === "E") {
    state.glance = Math.max(-0.38, state.glance - 0.12); renderCurrent();
  } else if (e.key === "r" || e.key === "R") {
    state.glance = 0; renderCurrent();
  }
});

showValues();
try {
  drawCabScene = await createRenderer($("cab-canvas"), await api("./api/scene"));
} catch (error) {
  console.warn("Live 3D unavailable, showing Gym observations.", error);
  state.showObs = true;
  $("view-toggle").disabled = true;
}
resetEpisode();
