const base = import.meta.env.VITE_API_BASE_URL?.trim().replace(/\/+$/, "");
const form = document.querySelector("form");
const button = form.querySelector("button");
const message = document.querySelector("#message");
const results = document.querySelector("#results");
const metrics = results.querySelector("dl");

if (!base) {
  button.disabled = true;
  message.textContent = "Set VITE_API_BASE_URL in Vercel and redeploy to connect Drivox.";
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  button.disabled = true;
  results.hidden = true;
  message.textContent = "Analyzing frame…";
  try {
    const response = await fetch(base + "/api/v1/predict/frame", {
      method: "POST",
      body: new FormData(form),
      signal: AbortSignal.timeout(60000)
    });
    if (!response.ok) throw new Error("The API returned HTTP " + response.status + ".");
    const frame = await response.json();
    if (!frame.face_detected) {
      message.textContent = "No face detected. Try a clear, front-facing image.";
      return;
    }
    metrics.replaceChildren();
    for (const [label, value] of Object.entries({
      Status: frame.status,
      "Fatigue score": frame.fatigue_score.toFixed(2),
      "Eye aspect ratio": frame.ear.toFixed(3),
      "Mouth aspect ratio": frame.mar.toFixed(3),
      "Inference time": frame.latency_ms.toFixed(1) + " ms"
    })) {
      const term = document.createElement("dt");
      const detail = document.createElement("dd");
      term.textContent = label;
      detail.textContent = value;
      metrics.append(term, detail);
    }
    results.hidden = false;
    message.textContent = "Analysis complete.";
  } catch (error) {
    message.textContent = "Analysis failed. Check the interview tunnel and try again. " + error.message;
  } finally {
    button.disabled = false;
  }
});
