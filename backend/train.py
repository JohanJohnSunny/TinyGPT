import argparse
import json
from pathlib import Path
import torch

from backend.model import GPTLanguageModel

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "input.txt"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"

BATCH_SIZE = 64
BLOCK_SIZE = 256
MAX_ITERS = 5000
FINE_TUNE_ITERS = 800
EVAL_INTERVAL = 200
LEARNING_RATE = 3e-4
FINE_TUNE_LR = 1e-4
EVAL_ITERS = 100
N_EMBD = 384
N_HEAD = 6
N_LAYER = 6
DROPOUT = 0.2
SEED = 1337


def load_corpus() -> str:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Training data not found at {DATA_PATH}. Place input.txt in data/.")

    parts = [DATA_PATH.read_text(encoding="utf-8")]
    if LEARNED_PROMPTS_PATH.exists():
        extra = LEARNED_PROMPTS_PATH.read_text(encoding="utf-8").strip()
        if extra:
            parts.append("\n\n" + extra + "\n")
    return "".join(parts)


def get_batch(split: str, train_data: torch.Tensor, val_data: torch.Tensor, block_size: int, device: str):
    data = train_data if split == "train" else val_data
    max_start = max(1, len(data) - block_size - 1)
    ix = torch.randint(max_start, (BATCH_SIZE,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)

@torch.no_grad()
def estimate_loss(
    model: GPTLanguageModel,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    block_size: int,
    device: str,
):
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            xb, yb = get_batch(split, train_data, val_data, block_size, device)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def main():
    parser = argparse.ArgumentParser(description="Train or fine-tune TinyGPT")
    parser.add_argument(
        "--fine-tune",
        action="store_true",
        help="Load existing checkpoint & vocab.json and continue training on updated data + logged prompts",
    )
    args = parser.parse_args()

    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on device: {device} | fine_tune={args.fine_tune}")

    text = load_corpus()
    weights_path = CHECKPOINT_DIR / "gpt_model.pt"
    config_path = CHECKPOINT_DIR / "vocab.json"

    if args.fine_tune and config_path.exists() and weights_path.exists():
        saved_cfg = json.loads(config_path.read_text(encoding="utf-8"))
        chars = saved_cfg["chars"]
        n_embd = saved_cfg["n_embd"]
        block_size = saved_cfg["block_size"]
        n_head = saved_cfg["n_head"]
        n_layer = saved_cfg["n_layer"]
        dropout = saved_cfg.get("dropout", DROPOUT)
        max_iters = FINE_TUNE_ITERS
        lr = FINE_TUNE_LR
    else:
        chars = sorted(list(set(text)))
        n_embd = N_EMBD
        block_size = BLOCK_SIZE
        n_head = N_HEAD
        n_layer = N_LAYER
        dropout = DROPOUT
        max_iters = MAX_ITERS
        lr = LEARNING_RATE

    vocab_size = len(chars)

    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    encode = lambda s: [stoi[c] for c in s if c in stoi]
    decode = lambda l: "".join([itos[i] for i in l])

    data = torch.tensor(encode(text), dtype=torch.long)
    split_idx = max(1, int(0.9 * len(data)))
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

    if args.fine_tune and weights_path.exists():
        model.load_state_dict(torch.load(weights_path, map_location=device))
        print(f"Loaded existing weights from {weights_path}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    for step in range(max_iters):
        if step % EVAL_INTERVAL == 0 or step == max_iters - 1:
            losses = estimate_loss(model, train_data, val_data, block_size, device)
            print(f"step {step:4d} | train loss: {losses['train']:.4f} | val loss: {losses['val']:.4f}")

        xb, yb = get_batch("train", train_data, val_data, block_size, device)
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
        "n_embd": n_embd,
        "block_size": block_size,
        "n_head": n_head,
        "n_layer": n_layer,
        "dropout": dropout,
    }
    config_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved updated checkpoint to {weights_path}")

    # Quick sample check after training
    model.eval()
    context = torch.zeros((1, 1), dtype=torch.long, device=device)
    print("\n--- Sample ---")
    print(decode(model.generate(context, max_new_tokens=200, temperature=0.8)[0].tolist()))


if __name__ == "__main__":
    main()