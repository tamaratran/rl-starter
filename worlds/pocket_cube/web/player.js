const el = id => document.getElementById(id);
let board = {seed: 200000, depth: 3, moves: []};
let busy = false, terminal = false;
function lock() {
  for (const id of ["agent", "retry", "new", "depth"]) el(id).disabled = busy;
  el("controls").disabled = busy || terminal;
}
async function run(fn) {
  if (busy) return;
  busy = true; lock();
  try { await fn(); }
  catch (err) { el("depth").value = board.depth; el("status").textContent = err.message; }
  finally { busy = false; lock(); }
}
async function show(next) {
  const res = await fetch("./board", {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(next)});
  if (!res.ok) throw Error("Could not load the cube. Retry this scramble.");
  const state = await res.json();
  board = next; terminal = state.reason !== "turning";
  el("cube").src = state.image;
  const verdict = terminal ? (state.score ? "Solved · 1/1" : "Turn limit · 0/1") : "In play";
  el("status").textContent = [verdict, state.turns + "/10 turns", board.moves.join(" ")].filter(Boolean).join("   ·   ");
}
function turn(move) { return show({...board, moves:[...board.moves,move]}); }
for (const [face,name] of [["U","Top"],["R","Right"],["F","Front"]]) {
  for (const reverse of [false,true]) {
    const b=document.createElement("button");
    b.textContent=name+" "+(reverse?"↺":"↻");
    b.onclick=()=>run(()=>turn(face+(reverse?"'":"")));
    el("moves").append(b);
  }
}
el("depth").onchange = ()=>run(()=>show({...board,depth:Number(el("depth").value),moves:[]}));
el("retry").onclick = ()=>run(()=>show({...board,moves:[]}));
el("new").onclick = ()=>run(()=>show({...board,seed:crypto.getRandomValues(new Uint32Array(1))[0],moves:[]}));
el("agent").onclick = ()=>run(async ()=>{
  await show({...board,moves:[]});
  const res=await fetch("./policy?seed="+board.seed+"&depth="+board.depth);
  if (!res.ok) throw Error("Could not load the trained agent. Try again.");
  for (const move of (await res.json()).moves) {
    await new Promise(r=>setTimeout(r,650));
    await turn(move);
  }
});
await run(()=>show(board));
