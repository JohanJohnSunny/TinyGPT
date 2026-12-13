from contextlib import asynccontextmanager
import json
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import torch

from backend.model import GPTLanguageModel

ROOT_DIR = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
FRONTEND_DIR = ROOT_DIR / "frontend"

class GenerateRequest(BaseModel):
    prompt: str = Field(default="", max_length=2000)
    max_new_tokens: int = Field(default=300, ge=1, le=2000)
    temperature: float = Field(default=0.8, ge=0.05, le=2.0)

@asynccontextmanager
async def lifespan(app: FastAPI):
    weights_path = CHECKPOINT_DIR / "gpt_model.pt"
    config_path = CHECKPOINT_DIR / "vocab.json"

    if not weights_path.exists() or not config_path.exists():
        raise RuntimeError(
            "Missing checkpoints in checkpoints/. Run `python -m backend.train` first."
        )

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