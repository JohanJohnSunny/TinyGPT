import json
from pathlib import Path
import torch

from backend.model import GPTLanguageModel

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "input.txt"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"