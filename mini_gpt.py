import time
import torch
import torch.nn as nn

B, T = 64, 256
C, N_HEAD, N_LAYER = 384, 6, 6

LR = 3e-4
MAX_STEPS = 1000
device = torch.device("cuda")

text = open("data/shakespeare.txt", "r", encoding="utf-8").read()
chars = sorted(set(text))
V = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: "".join(itos[i] for i in l)

data = torch.tensor(encode(text), dtype=torch.long, device=device)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]

def get_batch(split: str):
    src = train_data if split == "train" else val_data
    ix = torch.randint(len(src) - T - 1, (B,), device=device)
    x = torch.stack([src[i : i + T] for i in ix])
    y = torch.stack([src[i + 1 : i + T + 1] for i in ix])
    return x, y

def softmax(x):
    x_max = x.max(dim=-1, keepdim=True).values
    exps = torch.exp(x - x_max)
    return exps / exps.sum(dim=-1, keepdim=True)

def cross_entropy(x, y):
    x = x.float()
    x_max = x.max(dim=-1, keepdim=True).values
    log_probs = (x - x_max) - torch.log(torch.exp(x - x_max).sum(dim=-1, keepdim=True))
    return -log_probs[torch.arange(x.size(0), device=x.device), y].mean()

class CausalSetAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(C, 3 * C, bias = False)
        self.proj = nn.Linear(C, C, bias = False)

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        q = q.view(b, t, N_HEAD, c // N_HEAD).transpose(1, 2)
        k = k.view(b, t, N_HEAD, c // N_HEAD).transpose(1, 2)
        v = v.view(b, t, N_HEAD, c // N_HEAD).transpose(1, 2)

        head_dim = q.size(-1)

        scores = (q @ k.transpose(-2, -1)) * (head_dim ** -0.5) 

        mask = torch.triu(torch.ones(t, t, device=x.device, dtype=torch.bool), diagonal=1)

        scores = scores.masked_fill(mask, float("-inf"))
        weights = softmax(scores)

        out = weights @ v

        out = out.transpose(1, 2).contiguous().view(b, t, c)
        return self.proj(out)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.RMSNorm(C)
        self.attn = CausalSetAttention()
        self.norm2 = nn.RMSNorm(C)
        self.mlp = nn.Sequential(
            nn.Linear(C, 4 * C, bias=False),
            nn.SiLU(),
            nn.Linear(4 * C, C, bias=False)
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class MiniGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok_emb = nn.Embedding(V, C)
        self.pos_emb = nn.Embedding(T, C)
        self.blocks = nn.Sequential(*[Block() for _ in range(N_LAYER)])
        self.norm_f = nn.RMSNorm(C)
        self.head = nn.Linear(C, V, bias=False)

    def forward(self, idx, targets=None):
        b, t = idx.shape
        pos = torch.arange(t, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        x = self.norm_f(self.blocks(x))
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = cross_entropy(logits.view(-1, V), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=300):
        self.eval()
        for _ in range(max_new_tokens):
            logits, loss = self.forward(idx[:, -T:])
            final = softmax(logits[:, -1, :])
            next_id = torch.multinomial(final, 1)
            idx = torch.cat([idx, next_id], dim=1)

        return idx

model = MiniGPT().to(device)
print(f"Params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

torch.cuda.synchronize()
t0 = time.perf_counter()

for step in range(MAX_STEPS):
    x, y = get_batch("train")
    optimizer.zero_grad()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _, loss = model(x, y)
    loss.backward()
    optimizer.step()

    if step % 200 == 199 or step == 0:
        torch.cuda.synchronize()
        print(f"step {step + 1:4d} | loss = {loss.item():.4f} | elapsed = {time.perf_counter() - t0:.1f}s")


prompt = torch.tensor([encode("ROMEO:\n")], dtype=torch.long, device=device)
out = model.generate(prompt, max_new_tokens=300)
print("\n=== generated ===\n" + decode(out[0].tolist()))