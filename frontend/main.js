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
let activeRun;
const video = get("clip");
const samples = get("samples");
function clearSamples() {
  samples.replaceChildren();
  samples.hidden = true;
}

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
  isVideo = file.type.startsWith("video/") || /\.(mp4|webm|mov|m4v)$/i.test(file.name);
  selected = isVideo || ["image/jpeg","image/png"].includes(file.type) ? file : null;
  for (const element of [preview, video]) {
    if (element.src.startsWith("blob:")) URL.revokeObjectURL(element.src);
    element.removeAttribute("src");
    element.hidden = true;
  }
  clearSamples();
  video.load();
  if (selected) {
    const player = isVideo ? video : preview;
    player.src = URL.createObjectURL(selected);
    player.hidden = false;
  }
  get("limit-label").hidden = !isVideo;
  button.textContent = isVideo ? "Analyze video ↗" : "Analyze frame ↗";
  get("file-label").textContent = selected ? file.name : "Drop a driver video or image here";
  get("file-hint").textContent = selected ? "Click to replace file" : "Browser-playable video · JPG or PNG";
  for (const id of ["score","ear","mar","latency"]) get(id).textContent = "—";
  message.textContent = selected ? "Ready for analysis." : "Choose a browser-playable video, JPG, or PNG.";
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

async function predict(image, signal, clipId) {
  const body = new FormData();
  body.append("file", image, "frame.jpg");
  if (clipId) body.append("clip_id", clipId);
  const response = await fetch(base + "/api/v1/predict/frame", {
    method: "POST", body, signal: AbortSignal.any([signal, AbortSignal.timeout(60000)])
  });
  if (!response.ok) throw new Error("API returned HTTP " + response.status + ".");
  return response.json();
}

async function samplePlayback(signal) {
  const clipId = crypto.randomUUID();
  clearSamples();
  const interval = Number(get("interval").value);
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  video.currentTime = 0;
  await video.play();
  const scale = Math.min(1, 640 / Math.max(video.videoWidth, video.videoHeight));
  canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
  canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
  let count = 0;
  let last = -Infinity;
  while (!video.ended) {
    signal.throwIfAborted();
    const time = video.currentTime;
    if (video.readyState >= 2 && time - last >= interval) {
      last = time;
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const jpeg = await new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", 0.8));
      if (!jpeg) throw new Error("Could not capture the video frame.");
      const frame = await predict(jpeg, signal, clipId);
      const tile = document.createElement("figure");
      const image = document.createElement("img");
      image.src = canvas.toDataURL("image/jpeg", 0.65);
      image.alt = "Sampled frame at " + time.toFixed(1) + " seconds";
      const caption = document.createElement("figcaption");
      caption.textContent = time.toFixed(1) + " s · " + (frame.face_detected ? "score " + frame.fatigue_score.toFixed(2) : "no face");
      tile.append(image, caption);
      samples.append(tile);
      if (samples.children.length > 3) samples.firstElementChild.remove();
      samples.hidden = false;
      showFrame(frame, "Snapshot " + (++count) + " at " + time.toFixed(1) + " s · ");
    } else {
      if (video.error) throw new Error("Unable to decode this video.");
      await new Promise(resolve => setTimeout(resolve, 40));
    }
  }
  message.textContent += " · Playback complete";
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  if (busy) { activeRun.abort(); video.pause(); return; }
  if (!selected || !base) return;
  busy = true;
  activeRun = new AbortController();
  input.disabled = get("interval").disabled = true;
  button.textContent = "Stop analysis";
  message.textContent = isVideo ? "Playing clip and sampling frames…" : "Analyzing frame…";
  try {
    if (isVideo) await samplePlayback(activeRun.signal);
    else showFrame(await predict(selected, activeRun.signal));
  } catch (error) {
    message.textContent = activeRun.signal.aborted ? "Analysis stopped." : "Analysis failed. " + error.message;
  } finally {
    video.pause();
    busy = false;
    input.disabled = get("interval").disabled = false;
    button.textContent = isVideo ? "Analyze video ↗" : "Analyze frame ↗";
    checkEngine();
  }
});
