import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import torch

from backend.model import GPTLanguageModel
from backend.train import get_learned_prompts_fingerprint, train_model

ROOT_DIR = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
FRONTEND_DIR = ROOT_DIR / "frontend"

state: dict = {}


class GenerateRequest(BaseModel):
    prompt: str = Field(default="", max_length=2000)
    max_new_tokens: int = Field(default=300, ge=1, le=2000)
    temperature: float = Field(default=0.8, ge=0.05, le=2.0)


def _should_train_on_startup(weights_path: Path, config_path: Path) -> tuple[bool, bool]:
    """Return (should_train, fine_tune) based on checkpoint presence and learned_prompts changes."""
    if not weights_path.exists() or not config_path.exists():
        return True, False  # Initial training from scratch if no checkpoint exists yet

    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return True, False

    saved_hash = config.get("learned_prompts_hash")
    current_hash = get_learned_prompts_fingerprint()

    if saved_hash != current_hash:
        return True, True  # Learned prompts changed -> quick fine-tune on startup

    return False, True


@asynccontextmanager
async def lifespan(app: FastAPI):
    weights_path = CHECKPOINT_DIR / "gpt_model.pt"
    config_path = CHECKPOINT_DIR / "vocab.json"

    should_train, fine_tune = _should_train_on_startup(weights_path, config_path)
    if should_train:
        mode_label = "quick fine-tuning on updated prompts" if fine_tune else "initial training"
        print(f"Starting {mode_label}...")
        await asyncio.to_thread(train_model, fine_tune, fine_tune)

    config = json.loads(config_path.read_text(encoding="utf-8"))
    chars = config["chars"]
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GPTLanguageModel(
        vocab_size=config["vocab_size"],
        n_embd=config["n_embd"],
        block_size=config["block_size"],
        n_head=config["n_head"],
        n_layer=config["n_layer"],
        dropout=config.get("dropout", 0.0),
    ).to(device)

    model_state = torch.load(weights_path, map_location=device)
    model.load_state_dict(model_state)
    model.eval()

    state["model"] = model
    state["stoi"] = stoi
    state["itos"] = itos
    state["device"] = device
    state["block_size"] = config["block_size"]
    state["vocab_size"] = config["vocab_size"]

    yield
    state.clear()


app = FastAPI(title="TinyGPT API", lifespan=lifespan)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/")
def serve_home():
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="frontend/index.html not found")
    return FileResponse(index_file)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "device": state.get("device"),
        "vocab_size": state.get("vocab_size"),
        "block_size": state.get("block_size"),
    }


@app.post("/generate")
def generate_text(req: GenerateRequest):
    model: GPTLanguageModel | None = state.get("model")
    stoi: dict[str, int] | None = state.get("stoi")
    itos: dict[int, str] | None = state.get("itos")
    device: str | None = state.get("device")

    if model is None or stoi is None or itos is None or device is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    filtered_prompt = "".join(ch for ch in req.prompt if ch in stoi)

    if filtered_prompt:
        input_ids = [stoi[ch] for ch in filtered_prompt]
        context = torch.tensor([input_ids], dtype=torch.long, device=device)
    else:
        context = torch.zeros((1, 1), dtype=torch.long, device=device)

    output_ids = model.generate(
        context,
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
    )[0].tolist()

    full_text = "".join(itos[i] for i in output_ids)
<<<<<<< HEAD
    generated_only = full_text[len(filtered_prompt) :] if filtered_prompt else full_text

    if filtered_prompt.strip():
        LEARNED_PROMPTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LEARNED_PROMPTS_PATH.open("a", encoding="utf-8") as f:
            f.write(f"Prompt: {filtered_prompt.strip()}\nResponse: {generated_only.strip()}\n\n")
=======
    generated_only = full_text[len(filtered_prompt):] if filtered_prompt else full_text
>>>>>>> parent of cb54a58 (updating server.py so it could learn from my prompts)

    return {
        "prompt_used": filtered_prompt,
        "generated_text": generated_only,
        "full_text": full_text,
    }