const el = id => document.getElementById(id);
document.getElementById("directory").hidden = !location.pathname.endsWith("/cameraman/");
const axes = ["pan", "tilt", "zoom"];
const reference = el("reference"), movie = el("recording");
const store = "whim.camera.v1";
let actions = [], version = 0, debounce, end = false, busy = true, replay = false, blobUrl;

function values() { return Object.fromEntries(axes.map(key => [key, Number(el(key).value)])); }
function labels() {
  for (const key of axes) el(key).previousElementSibling.value = Number(el(key).value).toFixed(2);
}
function lock() {
  for (const key of axes) el(key).disabled = busy || end;
  el("record").disabled = busy || end;
  el("restart").disabled = el("example").disabled = el("back").disabled = busy;
}
function save() { try { sessionStorage.setItem(store, JSON.stringify(actions)); } catch {} }
async function post(path, args) {
  const res = await fetch("./"+path, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(args)});
  if (!res.ok) throw Error("Could not load the take. Try again.");
  return res;
}
function seek(video, time) {
  if (video.readyState >= 1) video.currentTime = time;
  else video.addEventListener("loadedmetadata", () => {video.currentTime = time;}, {once:true});
}
async function view(next = actions, preview = false) {
  const id = ++version;
  const camera = preview ? values() : null;
  if (!preview) { busy = true; lock(); }
  try {
    const data = await (await post("view", {actions:next, camera})).json();
    if (version !== id) return;
    actions = next;
    end = data.done;
    el("live").src = data.image;
    if (!preview) {
      save();
      axes.forEach((key, i) => {el(key).value = data.camera[i];});
      labels();
      reference.pause();
      seek(reference, data.time);
      el("progress").textContent = end ? "6 shots recorded" : "Shot "+(data.shot+1)+" / "+data.total;
      el("result").textContent = "";
      if (end) {
        const verdict = data.verdict;
        el("result").textContent = verdict.reason+" · "+verdict.score+"/1 · Worst frame error "+(100*verdict.worst_frame_error).toFixed(1)+"%";
        await showRecording(false);
      }
    }
  } catch (error) {
    if (version === id) el("result").textContent = error.message;
  } finally {
    if (version === id) {busy = false; lock();}
  }
}
function monitors(playing) {
  replay = playing;
  el("progress").hidden = playing;
  el("camera").hidden = el("live").hidden = playing;
  el("playback").hidden = movie.hidden = !playing;
}
function syncPlayingTake() {
  if (!replay || reference.paused || reference.seeking || movie.paused || movie.seeking) return;
  if (reference.readyState < 2 || movie.readyState < 2) return;
  // Follow the controls the operator is using. Default to the reference clock.
  const [leader, follower] = document.activeElement === movie ? [movie, reference] : [reference, movie];
  if (Math.abs(leader.currentTime - follower.currentTime) > 1 / 8) follower.currentTime = leader.currentTime;
}
reference.addEventListener("timeupdate", syncPlayingTake);
movie.addEventListener("playing", syncPlayingTake);
for (const [player, other] of [[reference, movie], [movie, reference]]) {
  player.addEventListener("ratechange", () => {
    if (replay && other.playbackRate !== player.playbackRate) other.playbackRate = player.playbackRate;
  });
}
async function startBoth() {
  reference.pause(); movie.pause();
  movie.playbackRate = reference.playbackRate;
  seek(reference, 0); seek(movie, 0);
  await Promise.all([reference.play(), movie.play()]).catch(() => {
    reference.pause(); movie.pause();
    el("play").focus();
  });
}
async function showRecording(example) {
  busy = true; lock(); clearTimeout(debounce); ++version;
  try {
    let url = "./matched.mp4";
    if (!example) {
      const result = await post("movie", {actions});
      if (blobUrl) URL.revokeObjectURL(blobUrl);
      blobUrl = URL.createObjectURL(await result.blob());
      url = blobUrl;
    }
    movie.src = el("download").href = url;
    el("monitor-label").textContent = example ? "Matched simulation" : "Your recorded take";
    el("back").textContent = end ? "New take" : "Back to camera";
    el("hint").hidden = true;
    monitors(true);
    await startBoth();
  } catch (error) {el("result").textContent = error.message;}
  finally {busy = false; lock();}
}
el("camera").onsubmit = event => {
  event.preventDefault(); clearTimeout(debounce);
  if (!busy && !end) view([...actions, values()]);
};
for (const key of axes) el(key).oninput = () => {
  labels(); clearTimeout(debounce); ++version;
  debounce = setTimeout(() => { if (!replay && !busy) view(actions, true); }, 70);
};
el("example").onclick = () => showRecording(true);
el("restart").onclick = () => {clearTimeout(debounce); view([]);};
el("play").onclick = startBoth;
el("back").onclick = () => {
  reference.pause(); movie.pause(); monitors(false);
  el("monitor-label").textContent = "Your camera";
  el("hint").hidden = false; view(end ? [] : actions);
};
try {
  const saved = JSON.parse(sessionStorage.getItem(store));
  if (Array.isArray(saved) && saved.length <= 6) actions = saved;
} catch {}
lock(); labels(); await view();
