const $ = id => document.getElementById(id);
const controls = ["steer","speed","duration","brake","send"];
const ctx = {id:null, calls:0, done:false, busy:false, playing:false, replay:null,
             next:0, timer:null, catalog:null, source:"Manual driver"};
const pauseLabel = "Ⅱ Pause";
function sync() {
  for (const id of controls) $(id).disabled = !ctx.id || ctx.busy || ctx.playing || ctx.done;
  for (const id of ["case","reset","driver"]) $(id).disabled = ctx.busy || ctx.playing;
  $("play").disabled = !ctx.catalog || ctx.busy;
  $("play").textContent = ctx.playing ? pauseLabel : ctx.replay && !ctx.done ? "▶ Resume" : "▶ Play";
  $("source").textContent = ctx.source;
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
  $("clock").textContent = data.elapsed.toFixed(1) + " s";
  $("count").textContent = ctx.calls;
  $("score").textContent = ctx.done ? (data.success ? "1 / 1" : "0 / 1") : "Pending";
  $("status").textContent = data.success ? "Parked" : ctx.done ? "Failed" : "Live";
  $("status").dataset.state = ctx.done && !data.success ? "failed" : "live";
  if (ctx.done) $("note").textContent = data.success ? "Parked. The verifier confirmed a clean entry and a full stop in the target zone." : "Attempt ended: " + data.reason + ".";
}
async function api(url, body) {
  const config = body === undefined ? {} : {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)};
  const res = await fetch(url,config);
  if (!res.ok) {
    const error = await res.json().catch(()=>({}));
    throw new Error(typeof error.detail === "string" ? error.detail : "Request failed ("+res.status+")");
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
async function reset(caseName = $("case").value, seed=42) {
  stopPlayback();
  ctx.busy = true;
  ctx.replay = null;
  ctx.id = null;
  ctx.catalog = null;
  ctx.source = "Manual driver";
  $("case").value = caseName;
  $("note").textContent = "";
  $("status").textContent = "Loading";
  $("history").innerHTML = '<p class="empty">Send a drive call or play a run to see each maneuver and its result.</p>';
  sync();
  try {
    const [first, catalog] = await Promise.all([api("./api/episodes",{case:caseName,seed}),api("./api/replays/"+caseName+"/"+seed)]);
    ctx.id = first.id;
    ctx.catalog = catalog;
    const driver = $("driver");
    driver.replaceChildren();
    if (catalog.model) driver.add(new Option("Claude Sonnet 4.6","model"));
    driver.add(new Option("Reference driver","reference"));
    $("steer").value = 0;
    $("speed").value = -2;
    showDuration(2);
    displayValues();
    apply(first);
  } finally { ctx.busy=false; sync(); }
}
function appendEntry(action, result) {
  if (ctx.calls === 1) $("history").replaceChildren();
  const row = document.createElement("div");
  row.className = "history-item";
  const number = document.createElement("span");
  number.textContent = "#"+String(ctx.calls).padStart(2,"0");
  const code = document.createElement("code");
  code.textContent = "drive("+Number(action.steer_deg.toFixed(1))+"°, "+Number(action.speed_mps.toFixed(2))+" m/s, "+Number(action.seconds.toFixed(2))+" s)";
  const reason = document.createElement("b");
  reason.textContent = result.reason === "driving" ? "Frame "+ctx.calls : result.reason;
  row.append(number,code,reason);
  $("history").prepend(row);
}
async function move(action) {
  ctx.busy = true; sync();
  try {
    const result = await api("./api/episodes/"+ctx.id+"/drive",{...action, revision:ctx.calls});
    apply(result);
    appendEntry(action,result);
  } finally { ctx.busy=false; sync(); }
}
async function replayStep() {
  if (!ctx.playing) return;
  try {
    const a = ctx.replay.actions[ctx.next];
    $("steer").value = a.steer_deg;
    $("speed").value = a.speed_mps;
    showDuration(a.seconds);
    displayValues();
    await move(a);
    ctx.next++;
    if (ctx.done || ctx.next >= ctx.replay.actions.length) {
      if (!ctx.done) {
        $("note").textContent = "Replay ended at the recorded call limit. The model did not park.";
        $("score").textContent = "0 / 1";
        $("status").textContent = "Call limit";
        ctx.done = true;
      }
      stopPlayback();
      ctx.replay = null;
      sync();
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
    ctx.next = 0;
    ctx.source = key === "model" ? "Recorded · "+selected.model : "Scripted reference";
    $("note").textContent = key === "model" ? "Replaying the model’s recorded tool calls on the original starting position." : "Executing the reference driver’s maneuvers in the simulator.";
  }
  ctx.playing = true; sync(); await replayStep();
}
$("case").onchange = () => reset().catch(problem);
$("reset").onclick = () => reset().catch(problem);
$("driver").onchange = () => {ctx.replay=null;sync();};
$("play").onclick = () => play().catch(problem);
$("speed").oninput = $("steer").oninput = displayValues;
$("brake").onclick = () => {$("speed").value=0;displayValues();};
$("send").onclick = () => {
  ctx.replay=null;ctx.source="Manual driver";$("note").textContent="";
  move({steer_deg:Number($("steer").value),speed_mps:Number($("speed").value),seconds:Number($("duration").value)}).catch(problem);
};
reset().catch(problem);
