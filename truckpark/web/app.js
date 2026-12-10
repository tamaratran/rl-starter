const $ = id => document.getElementById(id);
const controls = ["steer","speed","duration","brake","send"];
const ctx = {id:null, calls:0, done:false, busy:false, playing:false, replay:null,
             timer:null, catalog:null, replayKey:null, pending:null};
const storageKey = "dockyard.episode.v1";
function remember() {
  try {
    sessionStorage.setItem(storageKey, JSON.stringify({
      id:ctx.id, replayKey:ctx.replayKey, driver:$("driver").value, pending:ctx.pending
    }));
  } catch { /* Driving still works when browser storage is unavailable. */ }
}
const pauseLabel = "Ⅱ Pause";
function sync() {
  for (const id of controls) $(id).disabled = !ctx.id || ctx.busy || ctx.playing || ctx.done;
  $("case").disabled = ctx.busy || ctx.playing;
  $("driver").disabled = ctx.busy || ctx.playing || ctx.done;
  $("reset").disabled = $("retry").disabled = ctx.busy;
  $("play").disabled = !ctx.catalog || ctx.busy || ctx.done;
  $("play").textContent = ctx.playing ? pauseLabel : ctx.replay && !ctx.done ? "▶ Resume" : "▶ Play";
  $("source").textContent = ctx.replayKey === "model" ? $("driver").selectedOptions[0].text :
                            ctx.replayKey === "reference" ? "Reference driver" : "Manual driver";
}
function displayValues() {
  $("steer-out").value = Number($("steer").value) + "°";
  $("speed-out").value = Number($("speed").value).toFixed(1) + " m/s";
}
function showDuration(seconds) {
  const field = $("duration");
  field.querySelector("[data-temporary]")?.remove();
  let option = [...field.options].find(o => Number(o.value) === seconds);
  if (!option) {
    option = new Option(Number(seconds.toFixed(2)) + " s", seconds);
    option.dataset.temporary = "true";
    field.add(option);
  }
  field.value = option.value;
}
function apply(data) {
  ctx.calls = data.calls;
  ctx.done = data.reason !== "driving";
  $("frame").src = data.image;
  $("bay-frame").src = data.image;
  $("clock").textContent = data.elapsed.toFixed(1) + " s";
  $("count").textContent = ctx.calls;
  const limited = !ctx.done && ctx.replay && ctx.calls >= ctx.replay.actions.length;
  if (limited) ctx.done = true;
  const contact = data.reason.startsWith("contact: ");
  const title = contact ? "Crashed" : data.success ? "Parked" : limited ? "Call limit" : ctx.done ? "Run ended" : "Live";
  $("score").textContent = ctx.done ? (data.success ? "1 / 1" : "0 / 1") : "—";
  $("status").textContent = title;
  $("status").dataset.state = ctx.done && !data.success ? "failed" : "live";
  $("outcome").hidden = !ctx.done;
  $("outcome").dataset.success = data.success;
  if (ctx.done) {
    $("note").textContent = "";
    $("verdict").textContent = contact ? "Crashed into the "+data.reason.slice("contact: ".length)+"." :
      data.success ? "Parked safely in the bay." : limited ? "Replay reached its call limit." :
      "Run ended — "+data.reason+".";
  }
}
async function api(url, body) {
  const config = body === undefined ? {} : {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)};
  const res = await fetch(url,config);
  if (!res.ok) {
    const error = await res.json().catch(()=>({}));
    throw Object.assign(new Error(typeof error.detail === "string" ? error.detail : "Request failed ("+res.status+")"), {status:res.status});
  }
  return res.json();
}
function stopPlayback() {
  clearTimeout(ctx.timer);
  ctx.playing = false;
  sync();
}
function problem(error) {
  stopPlayback();
  $("note").textContent = error.message;
}
function setCatalog(catalog, driverKey) {
  ctx.catalog = catalog;
  const driver = $("driver");
  driver.replaceChildren();
  if (catalog.model) driver.add(new Option("Claude Sonnet 4.6","model"));
  driver.add(new Option("Reference driver","reference"));
  if (catalog[driverKey]) driver.value = driverKey;
}
function showAction(action) {
  $("steer").value = action.steer_deg;
  $("speed").value = action.speed_mps;
  showDuration(action.seconds);
  displayValues();
}
async function reset(caseName = $("case").value, seed=42, driverKey=$("driver").value) {
  stopPlayback();
  ctx.busy = true;
  ctx.replay = null;
  ctx.replayKey = null;
  ctx.pending = null;
  ctx.id = null;
  ctx.catalog = null;
  $("case").value = caseName;
  $("note").textContent = "";
  $("status").textContent = "Loading";
  $("history").innerHTML = '<p class="empty">No calls yet.</p>';
  sync();
  try {
    const [first, catalog] = await Promise.all([api("./api/episodes",{case:caseName,seed}),api("./api/replays/"+caseName+"/"+seed)]);
    ctx.id = first.id;
    setCatalog(catalog, driverKey);
    showAction({steer_deg:0, speed_mps:-2, seconds:2});
    apply(first);
    remember();
  } finally { ctx.busy=false; sync(); }
}
function appendEntry(action, result) {
  if (result.calls === 1) $("history").replaceChildren();
  const row = document.createElement("div");
  row.className = "history-item";
  const number = document.createElement("span");
  number.textContent = "#"+String(result.calls).padStart(2,"0");
  const code = document.createElement("code");
  code.textContent = "drive("+Number(action.steer_deg.toFixed(1))+"°, "+Number(action.speed_mps.toFixed(2))+" m/s, "+Number(action.seconds.toFixed(2))+" s)";
  const reason = document.createElement("b");
  reason.textContent = result.reason === "driving" ? "Frame "+result.calls : result.reason;
  row.append(number,code,reason);
  $("history").prepend(row);
}
async function move(action) {
  if (ctx.done || ctx.busy) return;
  ctx.busy = true; sync();
  ctx.pending = {...action, revision:ctx.calls};
  remember();
  try {
    const result = await api("./api/episodes/"+ctx.id+"/drive",ctx.pending);
    apply(result);
    appendEntry(action,result);
    ctx.pending = null;
    remember();
  } finally { ctx.busy=false; sync(); }
}
async function replayStep() {
  if (!ctx.playing) return;
  try {
    const a = ctx.replay.actions[ctx.calls];
    showAction(a);
    await move(a);
    if (ctx.done) {
      stopPlayback();
    } else if(ctx.playing) ctx.timer=setTimeout(replayStep,480);
  } catch (e) { problem(e); }
}
async function play() {
  if (ctx.playing) { stopPlayback(); return; }
  if (!ctx.replay || ctx.done) {
    const key = $("driver").value;
    const selected = ctx.catalog[key];
    await reset(selected.case,selected.seed);
    $("driver").value = key;
    ctx.replay = selected;
    ctx.replayKey = key;
    remember();
  }
  ctx.playing = true; sync(); await replayStep();
}
$("case").onchange = () => reset($("case").value,42,null).catch(problem);
$("controls-toggle").onclick = () => {
  const panel = $("drawer");
  panel.hidden = !panel.hidden;
  $("controls-toggle").setAttribute("aria-expanded", String(!panel.hidden));
};
$("reset").onclick = $("retry").onclick = () => reset().catch(problem);
$("driver").onchange = () => {ctx.replay=null; ctx.replayKey=null; remember(); sync();};
$("play").onclick = () => play().catch(problem);
$("speed").oninput = $("steer").oninput = displayValues;
$("brake").onclick = () => {$("speed").value=0;displayValues();};
$("send").onclick = () => {
  ctx.replay=null;ctx.replayKey=null;$("note").textContent="";
  move({steer_deg:Number($("steer").value),speed_mps:Number($("speed").value),seconds:Number($("duration").value)}).catch(problem);
};
async function openEpisode() {
  let saved;
  try { saved = JSON.parse(sessionStorage.getItem(storageKey)); } catch { /* No saved run. */ }
  if (!saved?.id) return reset("straight",42,null);
  ctx.busy = true;
  sync();
  try {
    const url = "./api/episodes/"+encodeURIComponent(saved.id);
    // Repeat an interrupted request with the same revision; the API applies it at most once.
    if (saved.pending) {
      try { await api(url+"/drive",saved.pending); }
      catch (e) { if (e.status !== 409) throw e; }
    }
    const data = await api(url);
    setCatalog(await api("./api/replays/"+data.case+"/"+data.seed), saved.driver);
    ctx.id = data.id;
    ctx.replayKey = ctx.catalog[saved.replayKey] ? saved.replayKey : null;
    ctx.replay = ctx.catalog[ctx.replayKey] || null;
    $("case").value = data.case;
    for (const row of data.history) appendEntry(row.action,row);
    showAction(data.history.at(-1)?.action || {steer_deg:0, speed_mps:-2, seconds:2});
    apply(data);
    remember();
  } catch (e) {
    if (e.status !== 404) throw e;
    await reset("straight",42,null);
    $("note").textContent = "Your previous run expired. A new attempt is ready.";
  } finally { ctx.busy=false; sync(); }
}
$("directory").hidden = !location.pathname.endsWith("/dockyard/");
openEpisode().catch(problem);
