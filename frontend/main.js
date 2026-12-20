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
let isVideo = false;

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
  isVideo = /\.(mp4|mov|webm|avi|m4v)$/i.test(file.name);
  selected = isVideo || ["image/jpeg","image/png"].includes(file.type) ? file : null;
  if (isVideo && file.size > 64 * 1024 * 1024) selected = null;
  if (preview.src.startsWith("blob:")) URL.revokeObjectURL(preview.src);
  preview.removeAttribute("src");
  preview.hidden = !selected || isVideo;
  if (selected && !isVideo) preview.src = URL.createObjectURL(selected);
  get("limit-label").hidden = !isVideo || !selected;
  get("limit").disabled = get("limit-label").hidden;
  button.textContent = isVideo ? "Analyze video ↗" : "Analyze frame ↗";
  get("file-label").textContent = selected ? file.name : "Drop a driver video or image here";
  get("file-hint").textContent = selected ? "Click to replace file" : "Video up to 64 MiB · JPG and PNG also supported";
  for (const id of ["score","ear","mar","latency"]) get(id).textContent = "—";
  message.textContent = selected ? "Ready for analysis." : "Choose a supported clip under 64 MiB, or a JPG or PNG.";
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
function showFrame(frame, prefix = "") {
    get("latency").textContent = frame.latency_ms.toFixed(0) + " ms";
    message.textContent = prefix + (frame.face_detected ? "Model status · " + frame.status : "No face detected.");
    get("score").textContent = frame.face_detected ? frame.fatigue_score.toFixed(2) : "—";
    get("ear").textContent = frame.face_detected ? frame.ear.toFixed(3) : "—";
    get("mar").textContent = frame.face_detected ? frame.mar.toFixed(3) : "—";
}

async function readVideo(response) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let pending = "";
  let complete = false;
  while (true) {
    const {value, done} = await reader.read();
    if (done) break;
    pending += value;
    const lines = pending.split("\n");
    pending = lines.pop();
    for (const line of lines) {
      const item = JSON.parse(line);
      if (item.error) throw new Error(item.error);
      if (item.complete) {
        complete = true;
        message.textContent += " · Analysis complete";
        continue;
      }
      preview.src = "data:image/jpeg;base64," + item.jpeg;
      preview.hidden = false;
      showFrame(item, "Frame " + item.index + " · ");
      await new Promise(resolve => setTimeout(resolve, 30));
    }
  }
  if (!complete) throw new Error("The video stream ended early.");
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  if (!selected || busy || !base) return;
  busy = true;
  input.disabled = button.disabled = true;
  message.textContent = "Analyzing frame…";
  const body = new FormData();
  body.append("file",selected);
  if (isVideo) body.append("max_frames", get("limit").value);
  get("limit").disabled = true;
  try {
    const response = await fetch(base + "/api/v1/predict/" + (isVideo ? "video" : "frame"), {
      method: "POST", body, signal: AbortSignal.timeout(isVideo ? 300000 : 60000)
    });
    if (!response.ok) throw new Error("API returned HTTP " + response.status + ".");
    if (isVideo) await readVideo(response);
    else showFrame(await response.json());
  } catch (error) {
    for (const id of ["score","ear","mar","latency"]) get(id).textContent = "—";
    message.textContent = "Analysis failed. Check the interview tunnel and retry. " + error.message;
  } finally {
    busy = false;
    get("limit").disabled = !isVideo;
    input.disabled = button.disabled = false;
    checkEngine();
  }
});
