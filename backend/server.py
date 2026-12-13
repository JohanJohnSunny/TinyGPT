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