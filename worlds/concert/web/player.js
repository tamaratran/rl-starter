const el = id => document.getElementById(id);
let actions = [], activeSeed, playing = false, busy = false, done = false;
const messages = {
  "met friend": "You found your friend in time. 1/1",
  "knockdown": "You knocked someone over. They punched you. Attempt ended. 0/1",
  "out of time": "Time ran out before you found your friend. 0/1"
};
function lock() {
  for (const button of el("moves").children) button.disabled = busy || playing || done;
  el("policy").disabled = el("seed").disabled = el("reset").disabled = busy || playing;
}
async function floor(next, seed = activeSeed) {
  const res = await fetch("./floor", {method:"POST", headers:{"Content-Type":"application/json"},
    body:JSON.stringify({seed, actions:next})});
  if (!res.ok) throw Error("Could not load this floor. Check the seed and try again.");
  const state = await res.json();
  activeSeed = seed;
  actions = next;
  el("floor").src = state.image;
  done = state.reason !== "walking";
  el("status").textContent = messages[state.reason] ?? state.remaining + " seconds left";
}
async function act(fn) {
  if (busy || playing) return;
  busy = true; lock();
  try { await fn(); } catch (err) { el("status").textContent = err.message; }
  finally { busy = playing = false; lock(); }
}
function onValidFloor(fn) {
  const input = el("seed");
  if (!input.reportValidity()) return;
  const seed = input.valueAsNumber;
  return act(() => fn(seed));
}
const reset = () => onValidFloor(seed => floor([], seed));
el("reset").onclick = el("seed").onchange = reset;
el("moves").onclick = event => {
  if (event.target.tagName === "BUTTON") act(() => floor([...actions, 2 * Number(event.target.value) + Number(el("pace").value)]));
};
el("policy").onclick = () => onValidFloor(async seed => {
  await floor([], seed);
  const res = await fetch("./policy?seed=" + activeSeed);
  if (!res.ok) throw Error("Could not run the trained policy.");
  playing = true; lock();
  for (const move of (await res.json()).actions) {
    await new Promise(resolve => setTimeout(resolve, 420));
    await floor([...actions, move]);
  }
});
await reset();
