const statusBadge = document.getElementById("status-badge");
const promptInput = document.getElementById("prompt-input");
const tokensSlider = document.getElementById("tokens-slider");
const tokensValue = document.getElementById("tokens-value");
const tempSlider = document.getElementById("temp-slider");
const tempValue = document.getElementById("temp-value");
const generateBtn = document.getElementById("generate-btn");
const clearBtn = document.getElementById("clear-btn");
const outputBox = document.getElementById("output-box");
const metaInfo = document.getElementById("meta-info");

tokensSlider.addEventListener("input", () => {
  tokensValue.textContent = tokensSlider.value;
});

tempSlider.addEventListener("input", () => {
  tempValue.textContent = Number(tempSlider.value).toFixed(2);
});

document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    promptInput.value = chip.dataset.prompt || "";
    promptInput.focus();
  });
});

clearBtn.addEventListener("click", () => {
  outputBox.innerHTML = '<span class="muted">Your generated Shakespearean text will appear here...</span>';
  metaInfo.textContent = "";
});

async function checkHealth() {
  try {
    const res = await fetch("/health");
    if (!res.ok) throw new Error("Server error");
    const data = await res.json();
    statusBadge.textContent = `Ready (${data.device})`;
    statusBadge.className = "badge ready";
  } catch (err) {
    statusBadge.textContent = "Backend offline";
    statusBadge.className = "badge error";
  }
}

generateBtn.addEventListener("click", async () => {
  const payload = {
    prompt: promptInput.value,
    max_new_tokens: Number(tokensSlider.value),
    temperature: Number(tempSlider.value),
  };

  generateBtn.disabled = true;
  generateBtn.textContent = "Generating...";
  metaInfo.textContent = "";

  const start = performance.now();

  try {
    const res = await fetch("/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Generation failed");
    }

    const elapsedMs = Math.round(performance.now() - start);
    metaInfo.textContent = `${payload.max_new_tokens} tokens · temp ${payload.temperature.toFixed(2)} · ${elapsedMs} ms`;

    outputBox.innerHTML = "";
    if (data.prompt_used) {
      const promptSpan = document.createElement("span");
      promptSpan.className = "prompt-part";
      promptSpan.textContent = data.prompt_used;
      outputBox.appendChild(promptSpan);
    }

    const genSpan = document.createElement("span");
    genSpan.className = "gen-part";
    genSpan.textContent = data.generated_text;
    outputBox.appendChild(genSpan);
  } catch (err) {
    outputBox.innerHTML = `<span class="badge error">${err.message}</span>`;
  } finally {
    generateBtn.disabled = false;
    generateBtn.textContent = "Generate Text";
  }
});

checkHealth();