const byId = id => document.getElementById(id);
document.getElementById("directory").hidden = !location.pathname.endsWith("/grocery/");
const form = byId("choice");
const scenario = byId("scenario");
const join = byId("join");
for (let lane = 1; lane <= 5; lane++) {
  const label = document.createElement("label");
  const check = document.createElement("input");
  check.type = "checkbox";
  check.value = lane;
  label.append(check, " Lane " + lane);
  form.querySelector("fieldset").append(label);
  join.add(new Option("Lane " + lane, lane));
}

let recordings;
function lock(busy, ended = false) {
  for (const el of form.elements) el.disabled = busy || ended;
  scenario.disabled = busy;
  byId("retry").disabled = busy;
}
async function show(choice = null, driver = "") {
  lock(true);
  byId("verdict").textContent = "";
  try {
    const take = recordings[scenario.value];
    const res = await fetch("./board", {method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify({case:take.case, seed:take.seed, choice})});
    if (!res.ok) throw Error("Could not load this checkout board.");
    const result = await res.json();
    byId("board").src = result.image;
    byId("retry").hidden = !choice;
    if (choice) {
      byId("verdict").textContent = driver + "Joined lane " + choice.join_lane + " · " + result.reason + " · " + result.score + "/1";
    } else form.reset();
    lock(false, Boolean(choice));
  } catch (error) {
    byId("board").removeAttribute("src");
    byId("verdict").textContent = error.message;
    lock(false);
  }
}
form.onsubmit = event => {
  event.preventDefault();
  show({eligible_lanes:[...form.querySelectorAll("input:checked")].map(el => Number(el.value)), join_lane:Number(join.value)});
};
byId("watch").onclick = () => {
  const choice = recordings[scenario.value].actions[0];
  for (const check of form.querySelectorAll("input")) check.checked = choice.eligible_lanes.includes(Number(check.value));
  join.value = choice.join_lane;
  show(choice, "Claude Sonnet 4.6 · ");
};
byId("retry").onclick = scenario.onchange = () => show();
lock(true);
try {
  const response = await fetch("./recordings");
  if (!response.ok) throw Error("Could not load recorded runs. Refresh to retry.");
  recordings = await response.json();
  await show();
} catch (error) { byId("verdict").textContent = error.message; }
