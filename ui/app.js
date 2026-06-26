const $ = (id) => document.getElementById(id);
let recording = false, pollTimer = null, timerTimer = null, seconds = 0;

async function api(path, method = "GET") {
  const r = await fetch(path, { method });
  if (!r.ok) throw new Error(`${method} ${path} → HTTP ${r.status}`);
  return r.json();
}

function esc(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function fmt(s) {
  const m = String(Math.floor(s / 60)).padStart(2, "0");
  const ss = String(s % 60).padStart(2, "0");
  return `${m}:${ss}`;
}

function startTimer() {
  seconds = 0; $("timer").textContent = "00:00";
  timerTimer = setInterval(() => { seconds++; $("timer").textContent = fmt(seconds); }, 1000);
}
function stopTimer() { clearInterval(timerTimer); }

async function onToggle() {
  if (!recording) {
    await api("/api/start", "POST");
    recording = true;
    $("toggle").textContent = "Parar";
    $("toggle").classList.add("recording");
    $("status").textContent = "🔴 Gravando…";
    startTimer();
  } else {
    const r = await api("/api/stop", "POST");
    recording = false; stopTimer();
    $("toggle").textContent = "Iniciar gravação";
    $("toggle").classList.remove("recording");
    $("toggle").disabled = true;
    $("status").textContent = "⏳ Processando…";
    pollStatus(r.job_id);
  }
}

function pollStatus(jobId) {
  pollTimer = setInterval(async () => {
    const s = await api("/api/status");
    if (s.state === "done") {
      clearInterval(pollTimer);
      $("status").textContent = "✅ Pronto";
      $("toggle").disabled = false;
      showResult(jobId);
      loadSessions();
    } else if (s.state === "error") {
      clearInterval(pollTimer);
      $("status").textContent = "❌ Erro: " + (s.error || "");
      $("toggle").disabled = false;
    }
  }, 1000);
}

let currentResult = null;

async function showResult(id) {
  const d = await api(`/api/result/${id}`);
  currentResult = d;
  $("r-title").textContent = d.title;
  $("r-summary").textContent = d.summary;
  $("r-points").innerHTML = (d.key_points || []).map((p) => `<li>${esc(p)}</li>`).join("");
  $("r-transcript").textContent = d.transcript;
  $("result").classList.remove("hidden");
}

function resultAsText(d) {
  const pts = (d.key_points || []).map((p) => `- ${p}`).join("\n");
  return `# ${d.title}\n\n## Resumo\n${d.summary}\n\n## Pontos principais\n${pts}\n\n## Transcrição\n${d.transcript}`;
}

async function loadSessions() {
  const list = await api("/api/sessions");
  $("sessions").innerHTML = list
    .map((s) => `<li data-id="${s.id}">${esc(s.created_at)} — ${esc(s.title)}</li>`)
    .join("");
  document.querySelectorAll("#sessions li").forEach((li) =>
    li.addEventListener("click", () => showResult(li.dataset.id)));
}

$("toggle").addEventListener("click", onToggle);
$("copy").addEventListener("click", async () => {
  if (!currentResult) return;
  await navigator.clipboard.writeText(resultAsText(currentResult));
  $("copy").textContent = "Copiado!";
  setTimeout(() => ($("copy").textContent = "Copiar"), 1500);
});
$("open-folder").addEventListener("click", () => api("/api/open-folder", "POST"));
loadSessions();
