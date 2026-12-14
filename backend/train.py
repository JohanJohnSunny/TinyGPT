import json
from pathlib import Path
import torch

from backend.model import GPTLanguageModel

# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "input.txt"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"

# Hyperparameters (adjust n_embd, n_layer, max_iters for faster CPU testing)
BATCH_SIZE = 64
BLOCK_SIZE = 256
MAX_ITERS = 5000
EVAL_INTERVAL = 500
LEARNING_RATE = 3e-4
EVAL_ITERS = 200
N_EMBD = 384
N_HEAD = 6
N_LAYER = 6
DROPOUT = 0.2
SEED = 1337


def get_batch(split: str, train_data: torch.Tensor, val_data: torch.Tensor, device: str):
    """Sample a batch of input sequences x and next-token targets y of shape (B, T)."""
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - BLOCK_SIZE, (BATCH_SIZE,))
    x = torch.stack([data[i : i + BLOCK_SIZE] for i in ix])
    y = torch.stack([data[i + 1 : i + BLOCK_SIZE + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model: GPTLanguageModel, train_data: torch.Tensor, val_data: torch.Tensor, device: str):
    """Estimate average train and validation loss without updating weights."""
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            xb, yb = get_batch(split, train_data, val_data, device)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def main():
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on device: {device}")

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Training data not found at {DATA_PATH}. Place input.txt in data/.")

    text = DATA_PATH.read_text(encoding="utf-8")
    chars = sorted(list(set(text)))
    vocab_size = len(chars)

    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    encode = lambda s: [stoi[c] for c in s if c in stoi]
    decode = lambda l: "".join([itos[i] for i in l])

    data = torch.tensor(encode(text), dtype=torch.long)
    split_idx = int(0.9 * len(data))
    train_data = data[:split_idx]
    val_data = data[split_idx:]

    model = GPTLanguageModel(
        vocab_size=vocab_size,
        n_embd=N_EMBD,
        block_size=BLOCK_SIZE,
        n_head=N_HEAD,
        n_layer=N_LAYER,
        dropout=DROPOUT,
    ).to(device)

    param_millions = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model initialized with {param_millions:.2f}M parameters (vocab_size={vocab_size})")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    for step in range(MAX_ITERS):
        if step % EVAL_INTERVAL == 0 or step == MAX_ITERS - 1:
            losses = estimate_loss(model, train_data, val_data, device)
            print(
                f"step {step:4d} | train loss: {losses['train']:.4f} | val loss: {losses['val']:.4f}"
            )

        xb, yb = get_batch("train", train_data, val_data, device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    # Save weights and model/vocabulary metadata for the FastAPI inference server
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    weights_path = CHECKPOINT_DIR / "gpt_model.pt"
    config_path = CHECKPOINT_DIR / "vocab.json"

    torch.save(model.state_dict(), weights_path)

    metadata = {
        "chars": chars,
        "vocab_size": vocab_size,
        "n_embd": N_EMBD,
        "block_size": BLOCK_SIZE,
        "n_head": N_HEAD,
        "n_layer": N_LAYER,
        "dropout": DROPOUT,
    }
    config_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved weights to {weights_path}")
    print(f"Saved vocabulary & config to {config_path}")

    # Quick sample check after training
    model.eval()
    context = torch.zeros((1, 1), dtype=torch.long, device=device)
    sample = decode(model.generate(context, max_new_tokens=200)[0].tolist())
    print("\n--- Sample Generation ---")
    print(sample)


if __name__ == "__main__":
    main()