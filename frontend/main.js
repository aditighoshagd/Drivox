const base = import.meta.env.VITE_API_BASE_URL?.trim().replace(/\/+$/, "");
const get = id => document.getElementById(id);
const form = document.querySelector("form");
const button = form.querySelector("button");
const input = get("frame");
const drop = get("drop");
const preview = get("preview");
const message = get("message");
let selected = null;
let busy = false;

async function checkEngine() {
  let online = false;
  if (base) {
    try {
      const response = await fetch(base + "/health", {signal: AbortSignal.timeout(8000)});
      online = response.ok && (await response.json()).status === "HEALTHY";
    } catch { /* The presenter may start the engine later. */ }
  }
  get("engine").dataset.up = String(online);
  get("engine").textContent = online ? "Engine online" : "Engine offline";
}
checkEngine();
window.addEventListener("focus", checkEngine);

function select(file) {
  if (busy || !file) return;
  selected = ["image/jpeg","image/png"].includes(file.type) ? file : null;
  if (preview.src) URL.revokeObjectURL(preview.src);
  preview.removeAttribute("src");
  preview.hidden = !selected;
  if (selected) preview.src = URL.createObjectURL(selected);
  get("file-label").textContent = selected ? file.name : "Drop a driver image here";
  get("file-hint").textContent = selected ? "Click to replace image" : "or browse files · JPG, PNG";
  for (const id of ["score","ear","mar","latency"]) get(id).textContent = "—";
  message.textContent = selected ? "Frame ready for analysis." : "Choose a JPG or PNG image.";
  if (!base) message.textContent = "Set VITE_API_BASE_URL in Vercel and redeploy.";
  button.disabled = !selected || !base;
}
input.addEventListener("change", () => select(input.files[0]));
drop.addEventListener("dragover", event => {
  event.preventDefault();
  drop.classList.add("over");
});
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", event => {
  event.preventDefault();
  drop.classList.remove("over");
  select(event.dataTransfer.files[0]);
});
form.addEventListener("submit", async event => {
  event.preventDefault();
  if (!selected || busy || !base) return;
  busy = true;
  input.disabled = button.disabled = true;
  message.textContent = "Analyzing frame…";
  const body = new FormData();
  body.append("file",selected);
  try {
    const response = await fetch(base + "/api/v1/predict/frame", {
      method: "POST", body, signal: AbortSignal.timeout(60000)
    });
    if (!response.ok) throw new Error("API returned HTTP " + response.status + ".");
    const frame = await response.json();
    get("latency").textContent = frame.latency_ms.toFixed(0) + " ms";
    message.textContent = frame.face_detected ? "Model status · " + frame.status : "No face detected. Try a clear, front-facing photo.";
    get("score").textContent = frame.face_detected ? frame.fatigue_score.toFixed(2) : "—";
    get("ear").textContent = frame.face_detected ? frame.ear.toFixed(3) : "—";
    get("mar").textContent = frame.face_detected ? frame.mar.toFixed(3) : "—";
  } catch (error) {
    for (const id of ["score","ear","mar","latency"]) get(id).textContent = "—";
    message.textContent = "Analysis failed. Check the interview tunnel and retry. " + error.message;
  } finally {
    busy = false;
    input.disabled = button.disabled = false;
    checkEngine();
  }
});
