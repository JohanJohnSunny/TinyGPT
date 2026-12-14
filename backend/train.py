import argparse
import hashlib
import json
from pathlib import Path
import torch

from backend.model import GPTLanguageModel

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "input.txt"
LEARNED_PROMPTS_PATH = ROOT_DIR / "data" / "learned_prompts.txt"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"

BATCH_SIZE = 32
BLOCK_SIZE = 256
MAX_ITERS = 5000
QUICK_FINE_TUNE_ITERS = 150
EVAL_INTERVAL = 50
LEARNING_RATE = 3e-4
QUICK_FINE_TUNE_LR = 2e-4
EVAL_ITERS = 25
N_EMBD = 384
N_HEAD = 6
N_LAYER = 6
DROPOUT = 0.2
SEED = 1337


def get_learned_prompts_fingerprint() -> str:
    """Return a SHA-256 hash of learned_prompts.txt (or 'missing' if absent)."""
    if not LEARNED_PROMPTS_PATH.exists():
        return "missing"
    raw = LEARNED_PROMPTS_PATH.read_bytes()
    return hashlib.sha256(raw).hexdigest()


def load_corpus() -> str:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Training data not found at {DATA_PATH}. Place input.txt in data/.")

    parts = [DATA_PATH.read_text(encoding="utf-8")]
    if LEARNED_PROMPTS_PATH.exists():
        extra = LEARNED_PROMPTS_PATH.read_text(encoding="utf-8").strip()
        if extra:
            parts.append("\n\n" + extra + "\n")
    return "".join(parts)


def get_batch(
    split: str,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: str,
):
    data = train_data if split == "train" else val_data
    effective_batch = min(batch_size, max(1, len(data) - block_size - 1))
    max_start = max(1, len(data) - block_size - 1)
    ix = torch.randint(max_start, (effective_batch,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(
    model: GPTLanguageModel,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    block_size: int,
    eval_iters: int,
    device: str,
):
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_batch(split, train_data, val_data, block_size, BATCH_SIZE, device)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def train_model(fine_tune: bool = True, quick: bool = False) -> None:
    weights_path = CHECKPOINT_DIR / "gpt_model.pt"
    config_path = CHECKPOINT_DIR / "vocab.json"
    current_fingerprint = get_learned_prompts_fingerprint()

    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on device: {device} | fine_tune={fine_tune} | quick={quick}")

    text = load_corpus()
    has_checkpoint = weights_path.exists() and config_path.exists()
    saved_cfg = json.loads(config_path.read_text(encoding="utf-8")) if has_checkpoint else {}

    if fine_tune and has_checkpoint:
        chars = saved_cfg["chars"]
        n_embd = saved_cfg["n_embd"]
        block_size = saved_cfg["block_size"]
        n_head = saved_cfg["n_head"]
        n_layer = saved_cfg["n_layer"]
        dropout = saved_cfg.get("dropout", DROPOUT)
        max_iters = QUICK_FINE_TUNE_ITERS if quick else 800
        lr = QUICK_FINE_TUNE_LR if quick else 1e-4
        eval_iters = 15 if quick else EVAL_ITERS
        eval_interval = max(25, max_iters // 3)
    else:
        chars = sorted(list(set(text)))
        n_embd = N_EMBD
        block_size = BLOCK_SIZE
        n_head = N_HEAD
        n_layer = N_LAYER
        dropout = DROPOUT
        max_iters = MAX_ITERS
        lr = LEARNING_RATE
        eval_iters = EVAL_ITERS
        eval_interval = EVAL_INTERVAL

    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    encode = lambda s: [stoi[c] for c in s if c in stoi]
    decode = lambda l: "".join([itos[i] for i in l])

    encoded = encode(text)
    if len(encoded) <= block_size + 1:
        block_size = max(8, len(encoded) - 2)

    data = torch.tensor(encoded, dtype=torch.long)
    split_idx = max(1, int(0.9 * len(data)))
    train_data = data[:split_idx]
    val_data = data[split_idx:] if split_idx < len(data) else data

    model = GPTLanguageModel(
        vocab_size=vocab_size,
        n_embd=n_embd,
        block_size=block_size,
        n_head=n_head,
        n_layer=n_layer,
        dropout=dropout,
    ).to(device)

    if fine_tune and has_checkpoint:
        model.load_state_dict(torch.load(weights_path, map_location=device))
        print(f"Loaded existing weights from {weights_path}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    for step in range(max_iters):
        if step % eval_interval == 0 or step == max_iters - 1:
            losses = estimate_loss(model, train_data, val_data, block_size, eval_iters, device)
            print(f"step {step:4d}/{max_iters} | train loss: {losses['train']:.4f} | val loss: {losses['val']:.4f}")

        xb, yb = get_batch("train", train_data, val_data, block_size, BATCH_SIZE, device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), weights_path)

    metadata = {
        "chars": chars,
        "vocab_size": vocab_size,
        "n_embd": n_embd,
        "block_size": block_size,
        "n_head": n_head,
        "n_layer": n_layer,
        "dropout": dropout,
        "learned_prompts_hash": current_fingerprint,
    }
    config_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved checkpoint to {weights_path}")

    model.eval()
    context = torch.zeros((1, 1), dtype=torch.long, device=device)
    print("\n--- Quick Sample ---")
    print(decode(model.generate(context, max_new_tokens=120, temperature=0.7)[0].tolist()))


def main():
    parser = argparse.ArgumentParser(description="Train or fine-tune TinyGPT")
    parser.add_argument(
        "--from-scratch",
        action="store_true",
        help="Ignore existing checkpoints and train from random initialization",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a fast fine-tune pass",
    )
    args = parser.parse_args()
    train_model(fine_tune=not args.from_scratch, quick=args.quick)


if __name__ == "__main__":
    main()