"""
exp022_attack2_cliff_map.py — Attack 2: Cliff Mapping Grid
Grid: num_pairs in {2,4,6,8} x rank in {2,4,6,8,12,16,32}
D=32, seq_len=64, 1500 steps, batch=32, gamma=0.95
"""
import torch, torch.nn as nn, torch.nn.functional as F
import json, math
torch.manual_seed(42)

def make_batch(B, num_pairs, seq_len, vocab_size, device):
    keys = torch.randint(1, num_pairs+1, (B, num_pairs))
    vals = torch.randint(1, vocab_size+1, (B, num_pairs))
    q_idx = torch.randint(0, num_pairs, (B,))
    q_key = keys[torch.arange(B), q_idx]
    q_val = vals[torch.arange(B), q_idx]
    seq = torch.zeros(B, seq_len, dtype=torch.long)
    for i in range(num_pairs):
        seq[:, 2*i] = keys[:, i]
        seq[:, 2*i+1] = vals[:, i]
    seq[:, seq_len-1] = q_key
    return seq.to(device), q_val.to(device)

class LowRankGLA(nn.Module):
    def __init__(self, D, rank):
        super().__init__()
        self.D, self.rank = D, rank
        self.Wq = nn.Linear(D, D, bias=False)
        self.Wk = nn.Linear(D, rank, bias=False)
        self.Wv = nn.Linear(D, rank, bias=False)
        self.Wo = nn.Linear(rank, D, bias=False)
        self.Wg = nn.Linear(D, 1, bias=True)

    def forward(self, x):
        B, T, D = x.shape
        r = self.rank
        q  = self.Wq(x)         # (B,T,D)
        k  = self.Wk(x)         # (B,T,r)
        v  = self.Wv(x)         # (B,T,r)
        g  = torch.sigmoid(self.Wg(x))  # (B,T,1)
        S  = torch.zeros(B, r, r, device=x.device)
        outs = []
        Wk_T = self.Wk.weight   # (r,D)
        for t in range(T):
            gt = g[:, t, :]          # (B,1)
            kt = k[:, t, :]          # (B,r)
            vt = v[:, t, :]          # (B,r)
            qt = q[:, t, :]          # (B,D)
            # project query to r-space
            qt_r = qt @ Wk_T.T      # (B,r)
            S = gt.unsqueeze(-1) * S + torch.bmm(kt.unsqueeze(2), vt.unsqueeze(1))
            o_r = torch.bmm(qt_r.unsqueeze(1), S).squeeze(1)  # (B,r)
            outs.append(o_r)
        out = torch.stack(outs, dim=1)  # (B,T,r)
        return self.Wo(out) + x

class Model(nn.Module):
    def __init__(self, vocab_size, D, rank):
        super().__init__()
        self.embed = nn.Embedding(vocab_size+2, D)
        self.l1 = LowRankGLA(D, rank)
        self.l2 = LowRankGLA(D, rank)
        self.norm = nn.LayerNorm(D)
        self.head = nn.Linear(D, vocab_size+2)

    def forward(self, x):
        h = self.embed(x)
        h = self.l1(h); h = self.l2(h)
        return self.head(self.norm(h))

def train_cell(num_pairs, rank, D=32, seq_len=64, steps=1500, batch=32, lr=3e-3):
    vocab_size = max(32, num_pairs*4)
    device = torch.device('cpu')
    model = Model(vocab_size, D, rank)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_acc = 0.0
    for step in range(steps):
        x, y = make_batch(batch, num_pairs, seq_len, vocab_size, device)
        loss = F.cross_entropy(model(x)[:, -1, :], y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 300 == 299:
            with torch.no_grad():
                xa, ya = make_batch(256, num_pairs, seq_len, vocab_size, device)
                acc = (model(xa)[:,-1,:].argmax(-1)==ya).float().mean().item()
            best_acc = max(best_acc, acc)
            if acc >= 0.95: break
    with torch.no_grad():
        xa, ya = make_batch(512, num_pairs, seq_len, vocab_size, device)
        final = (model(xa)[:,-1,:].argmax(-1)==ya).float().mean().item()
    return max(best_acc, final)

if __name__ == '__main__':
    num_pairs_list = [2, 4, 6, 8]
    rank_list      = [2, 4, 6, 8, 12, 16, 32]
    results = {}
    print("Attack 2: Cliff Mapping Grid")
    print("-"*60)
    for np_ in num_pairs_list:
        results[np_] = {}
        for r in rank_list:
            acc = train_cell(np_, r)
            results[np_][r] = round(acc, 4)
            print(f"  num_pairs={np_}, rank={r:2d} -> acc={acc:.4f}", flush=True)
    print("\n=== GRID ===")
    header = f"{'np\\rank':>8} " + " ".join(f"{r:>6}" for r in rank_list)
    print(header)
    for np_ in num_pairs_list:
        row = f"{np_:>8} " + " ".join(f"{results[np_][r]:>6.3f}" for r in rank_list)
        print(row)
    print("\n=== CLIFF ANALYSIS ===")
    cliff_ranks = {}
    for np_ in num_pairs_list:
        cliff = None
        for r in rank_list:
            if results[np_][r] >= 0.80:
                cliff = r; break
        cliff_ranks[np_] = cliff
        ratio = f"{cliff/np_:.2f}" if cliff else "N/A"
        print(f"  num_pairs={np_}: cliff_rank={cliff}  ratio={ratio}")
    out = {'grid': {str(k): {str(r2): v for r2,v in v2.items()} for k,v2 in results.items()},
           'cliff_ranks': {str(k): v for k,v in cliff_ranks.items()}}
    with open('/home/azureuser/research-linear-attention/exp022_results.json','w') as f:
        json.dump(out, f, indent=2)
    print("Saved exp022_results.json")
