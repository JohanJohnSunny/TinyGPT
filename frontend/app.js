const $ = (id) => document.getElementById(id);
const promptInput = $("prompt-input"), tokens = $("tokens-slider"), temp = $("temp-slider");
const generateBtn = $("generate-btn"), copyBtn = $("copy-btn"), clearBtn = $("clear-btn");
const output = $("output-box"), meta = $("meta-info"), announce = $("announce"), badge = $("status-badge");
const contextHint = $("context-hint"), specVocab = $("spec-vocab"), specContext = $("spec-context");
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
let fullText = "";
let frame = 0;          // active typewriter frame
let controller = null;  // active request

// Scroll reveal
const reveals = document.querySelectorAll(".reveal");
if ("IntersectionObserver" in window) {
  document.documentElement.classList.add("js");
  const observer = new IntersectionObserver((entries) => {
    entries.filter((e) => e.isIntersecting).forEach((e) => {
      e.target.classList.add("visible");
      observer.unobserve(e.target);
    });
  }, { threshold: 0.05 });
  reveals.forEach((el) => observer.observe(el));
}

// Controls
tokens.addEventListener("input", () => { $("tokens-value").value = tokens.value; });
temp.addEventListener("input", () => { $("temp-value").value = Number(temp.value).toFixed(2); });
document.querySelectorAll("[data-prompt]").forEach((chip) => {
  chip.addEventListener("click", () => {
    promptInput.value = chip.dataset.prompt;
    promptInput.focus();
  });
});

function addSpan(className, text) {
  const span = document.createElement("span");
  span.className = className;
  span.textContent = text;
  output.appendChild(span);
  return span;
}

// Reveals text that has already arrived; long passages finish in about 6 seconds.
function typeOut(span, text) {
  if (reducedMotion.matches) { span.textContent = text; return; }
  const cursor = addSpan("cursor", "");
  cursor.setAttribute("aria-hidden", "true");
  const speed = Math.max(60, text.length / 6); // characters per second
  const start = performance.now();
  const step = (now) => {
    const count = Math.max(0, Math.floor(((now - start) / 1000) * speed));
    const follow = output.scrollHeight - output.scrollTop - output.clientHeight < 40;
    span.textContent = text.slice(0, count);
    if (follow) output.scrollTop = output.scrollHeight;
    if (count < text.length) frame = requestAnimationFrame(step);
    else cursor.remove();
  };
  frame = requestAnimationFrame(step);
}

function reset() {
  cancelAnimationFrame(frame);
  controller?.abort();
  controller = null;
  fullText = "";
  output.textContent = "";
  announce.textContent = "";
  meta.textContent = "No page set yet";
  copyBtn.disabled = true;
  copyBtn.textContent = "Copy Text";
  generateBtn.disabled = false;
  generateBtn.textContent = "Generate Text";
}
clearBtn.addEventListener("click", reset);

$("controls").addEventListener("submit", async (event) => {
  event.preventDefault();
  reset();
  const request = (controller = new AbortController());
  const payload = {
    prompt: promptInput.value,
    max_new_tokens: Number(tokens.value),
    temperature: Number(temp.value),
  };
  generateBtn.disabled = true;
  generateBtn.textContent = "Generating…";
  meta.textContent = "Waiting for the model";
  const start = performance.now();
  try {
    const res = await fetch("/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: request.signal,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const detail = Array.isArray(data.detail) ? data.detail.map((d) => d.msg).join("; ") : data.detail;
      throw new Error(detail || `The server returned ${res.status}.`);
    }
    const ms = Math.round(performance.now() - start);
    fullText = data.full_text;
    meta.textContent = `${payload.max_new_tokens} tokens, temp ${payload.temperature.toFixed(2)}, ${ms} ms`;
    copyBtn.disabled = false;
    output.scrollTop = 0;
    if (data.prompt_used) addSpan("prompt-part", data.prompt_used);
    typeOut(addSpan("gen-part", ""), data.generated_text);
    announce.textContent = "Text generated.";
  } catch (err) {
    if (request.signal.aborted) return;
    meta.textContent = "Generation failed";
    addSpan("error", `${err.message} Check that the server is running, then try again.`);
    announce.textContent = "Generation failed.";
  } finally {
    if (controller === request) {
      generateBtn.disabled = false;
      generateBtn.textContent = "Generate Text";
    }
  }
});

copyBtn.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(fullText);
    copyBtn.textContent = "Copied";
  } catch {
    copyBtn.textContent = "Copy blocked";
  }
  setTimeout(() => { copyBtn.textContent = "Copy Text"; }, 1500);
});

async function checkHealth() {
  let label = "Offline", state = "offline";
  try {
    const res = await fetch("/health");
    const data = await res.json();
    if (res.ok && data.status === "ok" && data.device) {
      label = `Ready · ${data.device.toUpperCase()}`;
      state = "ready";
      if (data.vocab_size && specVocab) {
        specVocab.textContent = `${data.vocab_size} symbols`;
      }
      if (data.block_size) {
        if (specContext) specContext.textContent = `${data.block_size}-char context window`;
        if (contextHint) {
          contextHint.textContent = `The model sees only the last ${data.block_size} characters. Unknown characters are dropped.`;
        }
      }
    }
  } catch { /* stays offline */ }
  badge.className = `status ${state}`;
  if (badge.lastElementChild.textContent !== label) badge.lastElementChild.textContent = label;
}
checkHealth();
setInterval(checkHealth, 15000);