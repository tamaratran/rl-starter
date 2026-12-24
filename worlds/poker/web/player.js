(() => {
  const sessionSubtitle = document.getElementById("sessionSubtitle");
  const handProgress = document.getElementById("handProgress");
  const scorePill = document.getElementById("scorePill");
  const handTitle = document.getElementById("handTitle");
  const handMeta = document.getElementById("handMeta");
  const handContext = document.getElementById("handContext");
  const clipPlayer = document.getElementById("clipPlayer");
  const stillViewer = document.getElementById("stillViewer");
  const stageTag = document.getElementById("stageTag");
  const modeVideoBtn = document.getElementById("modeVideo");
  const modeBoardBtn = document.getElementById("modeBoard");
  const pick0 = document.getElementById("pick0");
  const pick1 = document.getElementById("pick1");
  const verdictBox = document.getElementById("verdictBox");
  const verdictLabel = document.getElementById("verdictLabel");
  const verdictCards = document.getElementById("verdictCards");
  const verdictText = document.getElementById("verdictText");
  const nextBtn = document.getElementById("nextBtn");
  const historyList = document.getElementById("historyList");
  const histCount = document.getElementById("histCount");
  const tallyName0 = document.getElementById("tallyName0");
  const tallyName1 = document.getElementById("tallyName1");
  const tallyWins0 = document.getElementById("tallyWins0");
  const tallyWins1 = document.getElementById("tallyWins1");

  let hands = [];
  let currentIdx = 0;
  let currentData = null;
  let viewMode = "video"; // "video" | "board"
  let score = 0;
  let played = 0;
  let playerWins = [0, 0];
  let history = [];

  function formatCards(cards) {
    const suits = { s: "♠", h: "♥", d: "♦", c: "♣" };
    return (cards || [])
      .map((c) => (c.length === 2 ? c[0] + (suits[c[1]] || c[1]) : c))
      .join(" ");
  }

  function updateViewMode() {
    const hasVideo = Boolean(currentData && currentData.video_url);
    const showVideo = viewMode === "video" && hasVideo;
    clipPlayer.classList.toggle("hidden", !showVideo);
    stillViewer.classList.toggle("hidden", showVideo);
    modeVideoBtn.classList.toggle("active", showVideo);
    modeBoardBtn.classList.toggle("active", !showVideo);
    modeVideoBtn.disabled = !hasVideo;
  }

  function setMedia(data) {
    stillViewer.src = data.image || "";
    if (data.video_url) {
      clipPlayer.src = data.video_url;
      clipPlayer.muted = !data.revealed;
      clipPlayer.loop = !data.revealed;
      clipPlayer.load();
      clipPlayer.play().catch(() => {});
    } else {
      clipPlayer.removeAttribute("src");
    }
    updateViewMode();
  }

  function renderHistory() {
    histCount.textContent = `${history.length} revealed`;
    tallyWins0.textContent = String(playerWins[0]);
    tallyWins1.textContent = String(playerWins[1]);
    historyList.replaceChildren();
    if (history.length === 0) {
      const empty = document.createElement("div");
      empty.className = "hist-empty";
      empty.textContent =
        "Watch Hand 1 closely (eyes, hands, posture, bet sizing). After you predict, " +
        "the real showdown cards and outcome will appear here so you can profile both " +
        "players for the rest of the match.";
      historyList.appendChild(empty);
      return;
    }
    for (const h of history) {
      const item = document.createElement("div");
      item.className = `hist-item ${h.correct ? "ok" : "bad"}`;

      const top = document.createElement("div");
      top.className = "hist-top";
      const left = document.createElement("span");
      left.textContent = `Hand ${h.handNum}: ${h.winner_name} won`;
      const right = document.createElement("span");
      right.textContent = h.correct ? "✓ Right" : "✗ Missed";
      top.append(left, right);

      const cards = document.createElement("div");
      cards.className = "hist-cards";
      const line0 = document.createElement("div");
      line0.append(`${h.p0Name}: `);
      const b0 = document.createElement("b");
      b0.textContent = formatCards(h.hole_cards[0]);
      line0.append(b0, ` (${h.hand_ranks[0]})`);

      const line1 = document.createElement("div");
      line1.append(`${h.p1Name}: `);
      const b1 = document.createElement("b");
      b1.textContent = formatCards(h.hole_cards[1]);
      line1.append(b1, ` (${h.hand_ranks[1]})`);

      cards.append(line0, line1);
      item.append(top, cards);
      historyList.appendChild(item);
    }
  }

  let loading = false;

  async function loadHand(idx, { resetMatch = false } = {}) {
    if (loading) return;
    loading = true;
    const item = hands[idx];

    try {
      const res = await fetch("/hand", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ hand_id: item.id }),
      });
      if (!res.ok) {
        throw new Error(`Failed to load hand (${res.status})`);
      }
      const data = await res.json();

      const newMatch = idx > 0 && item.session_id !== hands[idx - 1].session_id;
      if (resetMatch) {
        score = 0;
        played = 0;
      }
      if (resetMatch || newMatch) {
        playerWins = [0, 0];
        history = [];
        renderHistory();
      }
      currentIdx = idx;
      currentData = data;
      handProgress.textContent = `Hand ${idx + 1} / ${hands.length}`;
      scorePill.textContent = `Score: ${score} / ${played}`;

      handTitle.textContent = data.title;
      handMeta.textContent = `${data.event} · Pot ${data.pot}`;
      handContext.textContent = data.commentary || "";

      const [p0, p1] = data.players;
      tallyName0.textContent = p0.name;
      tallyName1.textContent = p1.name;
      pick0.textContent = `1 · ${p0.name} (${p0.position})`;
      pick1.textContent = `2 · ${p1.name} (${p1.position})`;
      pick0.disabled = false;
      pick1.disabled = false;
      pick0.className = "pick";
      pick1.className = "pick";

      stageTag.textContent = "CARDS HIDDEN · READ FACES & ACTION";
      stageTag.classList.remove("revealed");
      verdictBox.classList.remove("show");

      setMedia(data);
    } finally {
      loading = false;
    }
  }

  async function submitGuess(guess) {
    if (!currentData || currentData.revealed) return;
    pick0.disabled = true;
    pick1.disabled = true;

    const res = await fetch("/hand", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ hand_id: currentData.hand_id, guess }),
    });
    const data = await res.json();
    currentData = data;

    played += 1;
    if (data.correct) score += 1;
    playerWins[data.winner] += 1;
    scorePill.textContent = `Score: ${score} / ${played}`;

    const [p0, p1] = data.players;
    history.push({
      handNum: currentIdx + 1,
      winner_name: data.winner_name,
      correct: data.correct,
      p0Name: p0.name,
      p1Name: p1.name,
      hole_cards: data.hole_cards,
      hand_ranks: data.hand_ranks,
    });
    renderHistory();

    const chosenBtn = guess === 0 ? pick0 : pick1;
    const winnerBtn = data.winner === 0 ? pick0 : pick1;
    chosenBtn.classList.add(data.correct ? "correct" : "wrong");
    if (!data.correct) winnerBtn.classList.add("correct");

    stageTag.textContent = `SHOWDOWN REVEALED · ${data.winner_name.toUpperCase()} WINS`;
    stageTag.classList.add("revealed");

    verdictLabel.textContent = data.correct
      ? `✓ Correct! ${data.winner_name} wins the showdown.`
      : `✗ Missed — ${data.winner_name} wins the showdown.`;
    verdictLabel.className = `verdict-label ${data.correct ? "ok" : "bad"}`;

    verdictCards.textContent =
      `${p0.name}: ${formatCards(data.hole_cards[0])} (${data.hand_ranks[0]})  vs  ` +
      `${p1.name}: ${formatCards(data.hole_cards[1])} (${data.hand_ranks[1]})`;
    verdictText.textContent = data.explanation;

    nextBtn.textContent =
      currentIdx + 1 < hands.length ? "Next Hand →" : "Replay Match ↺";
    verdictBox.classList.add("show");

    setMedia(data);
  }

  function advance() {
    if (loading || !currentData || !currentData.revealed) return;
    if (currentIdx + 1 < hands.length) {
      loadHand(currentIdx + 1);
    } else {
      loadHand(0, { resetMatch: true });
    }
  }

  modeVideoBtn.addEventListener("click", () => {
    viewMode = "video";
    updateViewMode();
  });
  modeBoardBtn.addEventListener("click", () => {
    viewMode = "board";
    updateViewMode();
  });
  pick0.addEventListener("click", () => submitGuess(0));
  pick1.addEventListener("click", () => submitGuess(1));
  nextBtn.addEventListener("click", advance);

  document.addEventListener("keydown", (e) => {
    const active = document.activeElement;
    if (active && active.tagName === "TEXTAREA") {
      return;
    }
    if (e.key === "1") submitGuess(0);
    else if (e.key === "2") submitGuess(1);
    else if (e.key === "n" || e.key === "N") advance();
    else if (e.key === "Enter" && !(active && active.tagName === "BUTTON")) {
      advance();
    }
  });

  async function init() {
    const res = await fetch("/hands");
    const payload = await res.json();
    hands = payload.hands || [];
    sessionSubtitle.textContent =
      `${payload.session_title} · ${hands.length} consecutive showdown hands`;
    renderHistory();
    if (hands.length > 0) {
      await loadHand(0);
    }
  }

  init();
})();
