const byId = id => document.getElementById(id);
byId("directory").hidden = !location.pathname.endsWith("/poker/");

const select = byId("hand");
const frame = byId("frame");
const pick0 = byId("pick0");
const pick1 = byId("pick1");
const nextBtn = byId("next");
const resetBtn = byId("reset-hand");
const verdict = byId("verdict");
const explain = byId("explain");
const scoreEl = byId("score");

let hands = [];
let busy = false;
let revealed = false;
const graded = new Map();

function updateScore() {
  const total = graded.size;
  let wins = 0;
  for (const ok of graded.values()) if (ok) wins++;
  scoreEl.textContent = total ? `Score: ${wins} / ${total} (${Math.round(100 * wins / total)}%)` : "Score: 0 / 0";
}

function setBusy(state) {
  busy = state;
  select.disabled = state;
  nextBtn.disabled = state;
  resetBtn.disabled = state;
  pick0.disabled = state || revealed;
  pick1.disabled = state || revealed;
}

async function loadHand(handId, guess = null) {
  setBusy(true);
  try {
    const res = await fetch("./hand", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({hand_id: handId, guess}),
    });
    if (!res.ok) throw Error("Could not load this poker hand.");
    const data = await res.json();
    frame.src = data.image;
    revealed = Boolean(data.revealed);
    const [p0, p1] = data.players;
    pick0.textContent = `1 · Predict ${p0.name} (${p0.position})`;
    pick1.textContent = `2 · Predict ${p1.name} (${p1.position})`;
    resetBtn.hidden = !revealed;

    if (revealed) {
      if (!graded.has(handId)) graded.set(handId, Boolean(data.success));
      updateScore();
      verdict.className = data.success ? "ok" : "miss";
      verdict.textContent = `${data.success ? "Correct" : "Wrong"} · ${data.reason} · ${data.score}/1`;
      explain.textContent = data.explanation || "";
    } else {
      verdict.className = "";
      verdict.textContent = "Hole cards hidden — predict who wins at showdown.";
      explain.textContent = "";
    }
  } catch (err) {
    verdict.className = "miss";
    verdict.textContent = err.message;
  } finally {
    setBusy(false);
  }
}

pick0.onclick = () => !busy && !revealed && loadHand(select.value, 0);
pick1.onclick = () => !busy && !revealed && loadHand(select.value, 1);
resetBtn.onclick = () => !busy && loadHand(select.value, null);
select.onchange = () => !busy && loadHand(select.value, null);
nextBtn.onclick = () => {
  if (busy || !hands.length) return;
  const idx = (hands.findIndex(h => h.id === select.value) + 1) % hands.length;
  select.value = hands[idx].id;
  loadHand(select.value, null);
};

window.addEventListener("keydown", event => {
  if (busy || event.metaKey || event.ctrlKey || event.altKey) return;
  if (event.key === "1" && !revealed) loadHand(select.value, 0);
  else if (event.key === "2" && !revealed) loadHand(select.value, 1);
  else if (event.key.toLowerCase() === "n") nextBtn.click();
});

try {
  const res = await fetch("./hands");
  if (!res.ok) throw Error("Could not load broadcast hands.");
  hands = await res.json();
  for (const h of hands) {
    select.add(new Option(`${h.title} — ${h.event}`, h.id));
  }
  if (hands.length) await loadHand(hands[0].id, null);
} catch (err) {
  verdict.className = "miss";
  verdict.textContent = err.message;
}
