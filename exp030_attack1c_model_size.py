"""
Attack 1c — Model Size (D) Sweep
Hold num_pairs=4, seq_len=64, vary D in {16, 32, 64, 128}.
Does minimum useful rank scale with D, or stay fixed?
"""
import torch, torch.nn as nn, torch.optim as optim
import random, pickle, time

torch.manual_seed(42)

def make_batch(batch, num_pairs, seq_len, vocab):
    B, S, V = batch, seq_len, vocab
    xs = torch.zeros(B, S, V)
    ys = torch.zeros(B, V)
    for b in range(B):
        keys   = random.sample(range(V//2), num_pairs)
        values = random.sample(range(V//2, V), num_pairs)
        pairs  = list(zip(keys, values))
        random.shuffle(pairs)
        positions = sorted(random.sample(range(0, S-1), num_pairs))
        for pos,(k,v) in zip(positions, pairs):
            xs[b, pos, k] = 1.0
            xs[b, pos, v] = 1.0
        qk, qv = random.choice(pairs)
        xs[b, S-1, qk] = 1.0
        ys[b, qv] = 1.0
    return xs, ys

class LowRankGLA(nn.Module):
    def __init__(self, d, rank, gamma=0.95):
        super().__init__()
        self.d=d; self.rank=rank; self.gamma=gamma
        self.Wq=nn.Linear(d,d,bias=False)
        self.Wk=nn.Linear(d,d,bias=False)
        self.Wv=nn.Linear(d,d,bias=False)
        self.Wo=nn.Linear(d,d,bias=False)
        if rank < d:
            self.Wu =nn.Linear(d,rank,bias=False)
            self.Wvp=nn.Linear(d,rank,bias=False)
        self.gate=nn.Linear(d,d,bias=True)

    def forward(self, x):
        B,S,D=x.shape
        q=self.Wq(x); k=self.Wk(x); v=self.Wv(x)
        g=torch.sigmoid(self.gate(x))
        outs=[]
        if self.rank < self.d:
            U=self.Wu(x); Vp=self.Wvp(x)
            su=torch.zeros(B,self.rank); sv=torch.zeros(B,self.rank)
            for t in range(S):
                su=self.gamma*su+U[:,t,:]
                sv=self.gamma*sv+Vp[:,t,:]
                w=(q[:,t,:self.rank]*su).sum(-1,keepdim=True)
                out=torch.zeros(B,D)
                out[:,:self.rank]=w*sv
                outs.append(out*g[:,t,:])
        else:
            state=torch.zeros(B,D,D)
            for t in range(S):
                state=self.gamma*state+torch.bmm(k[:,t,:].unsqueeze(2),v[:,t,:].unsqueeze(1))
                out=torch.bmm(q[:,t,:].unsqueeze(1),state).squeeze(1)
                outs.append(out*g[:,t,:])
        return self.Wo(torch.stack(outs,dim=1))

class RecallModel(nn.Module):
    def __init__(self, d, vocab, rank, gamma=0.95):
        super().__init__()
        self.embed=nn.Linear(vocab,d,bias=False)
        self.gla=LowRankGLA(d,rank,gamma)
        self.head=nn.Linear(d,vocab,bias=False)
    def forward(self,x):
        h=self.embed(x); h=self.gla(h); return self.head(h[:,-1,:])

def run_exp(D, rank, num_pairs=4, seq_len=64, steps=1500, batch=32, vocab=32):
    model=RecallModel(D,vocab,rank)
    opt=optim.Adam(model.parameters(),lr=1e-3)
    crit=nn.CrossEntropyLoss()
    t0=time.time(); correct=total=0; accs=[]
    for step in range(steps):
        x,y=make_batch(batch,num_pairs,seq_len,vocab)
        logits=model(x); labels=y.argmax(-1)
        loss=crit(logits,labels)
        opt.zero_grad(); loss.backward(); opt.step()
        correct+=(logits.argmax(-1)==labels).sum().item(); total+=batch
        if (step+1)%200==0:
            accs.append(correct/total); correct=total=0
    return (accs[-1] if accs else 0.0), (time.time()-t0)

Ds = [16, 32, 64, 128]
num_pairs = 4; seq_len = 64

rank_sets = {
    16:  [2, 4, 8, 16],
    32:  [2, 4, 8, 32],
    64:  [2, 4, 8, 16, 64],
    128: [2, 4, 8, 16, 128],
}

print("Attack 1c: Model Size (D) Sweep")
print(f"num_pairs={num_pairs}, seq_len={seq_len}, steps=1500")
print("-"*60)

results = {}
for D in Ds:
    results[D] = {}
    for r in rank_sets[D]:
        acc, t = run_exp(D, r, num_pairs=num_pairs, seq_len=seq_len)
        results[D][r] = acc
        print(f"  D={D:3d} rank={r:3d} => acc={acc:.3f}  ({t:.0f}s)")

print("\n=== Attack 1c Summary ===")
min_ranks = {}
for D in Ds:
    full_rank = max(rank_sets[D])
    full_acc = results[D][full_rank]
    min_r = full_rank
    for r in sorted(rank_sets[D]):
        if results[D][r] >= full_acc - 0.02:
            min_r = r
            break
    min_ranks[D] = min_r
    print(f"  D={D:3d}  min_rank={min_r:3d}  full_acc={full_acc:.3f}  ratio={min_r/D:.2f}")

print("\nConclusion:")
print("If min_rank stays ~8 regardless of D -> rank is task-determined (HOLDS)")
print("If min_rank scales with D -> rank is model-size dependent (BREAKS)")

with open("exp030_results.pkl","wb") as f:
    pickle.dump({"results":results,"Ds":Ds,"rank_sets":rank_sets,
                 "min_ranks":min_ranks,"num_pairs":num_pairs},f)
print("Saved to exp030_results.pkl")
