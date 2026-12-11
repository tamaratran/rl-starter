const el = id => document.getElementById(id);
let board = {seed: 200000, depth: 3, moves: []};
let busy = false;
let terminal = false;

function lock() {
  for (const id of ["agent", "retry", "new", "depth"]) el(id).disabled = busy;
  el("controls").disabled = busy || terminal;
}

async function run(fn) {
  if (busy) return;
  busy = true;
  lock();
  try {
    await fn();
  } catch (err) {
    el("depth").value = board.depth;
    el("status").textContent = err.message;
  } finally {
    busy = false;
    lock();
  }
}

async function show(next) {
  const res = await fetch("./board", {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(next)
  });
  if (!res.ok) throw Error("Could not load the puzzle. Retry this scramble.");
  const state = await res.json();
  board = next;
  terminal = state.reason !== "turning";
  el("net").src = state.image;
  el("solid").src = state.solid;
  const result = terminal ? (state.score ? "Solved · 1/1" : "Twist limit · 0/1") : "In play";
  el("status").textContent = [result, state.turns + "/10 twists", board.moves.join(" ")].filter(Boolean).join("   ·   ");
}

function turn(move) {
  return show({...board, moves: [...board.moves, move]});
}

for (const [axis, name] of [["U", "Up"], ["L", "Left"], ["R", "Right"], ["B", "Back"]]) {
  const group = document.createElement("span");
  for (const reverse of [false, true]) {
    const button = document.createElement("button");
    button.textContent = axis + (reverse ? " ↺" : " ↻");
    button.setAttribute("aria-label", name + (reverse ? " counterclockwise" : " clockwise"));
    button.onclick = () => run(() => {
      const tip = document.querySelector("input[name=piece]:checked").value === "tip";
      return turn((tip ? axis.toLowerCase() : axis) + (reverse ? "'" : ""));
    });
    group.append(button);
  }
  el("moves").append(group);
}

el("depth").onchange = () => run(() => show({...board, depth: Number(el("depth").value), moves: []}));
el("retry").onclick = () => run(() => show({...board, moves: []}));
el("new").onclick = () => run(() => show({...board, seed: crypto.getRandomValues(new Uint32Array(1))[0], moves: []}));
el("agent").onclick = () => run(async () => {
  await show({...board, moves: []});
  const res = await fetch("./policy?seed=" + board.seed + "&depth=" + board.depth);
  if (!res.ok) throw Error("Could not load the trained agent. Try again.");
  for (const move of (await res.json()).moves) {
    await new Promise(resolve => setTimeout(resolve, 650));
    await turn(move);
  }
});
await run(() => show(board));
