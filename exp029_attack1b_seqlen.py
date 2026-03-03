"""
Attack 1b — Sequence Length Stress Test
Hold num_pairs=4, vary seq_len in {64, 128, 256, 512}.
Does rank-8 factorization still match full-rank at longer sequences?
D=32, 1500 steps, batch=32, gamma=0.95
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
        if num_pairs < S - 1:
            positions = sorted(random.sample(range(0, S-1), num_pairs))
        else:
            positions = list(range(num_pairs))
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

def run_exp(num_pairs, seq_len, rank, steps=1500, batch=32, D=32, vocab=32):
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

num_pairs=4; seq_lens=[64,128,256,512]; ranks=[8,32]; D=32; vocab=32; steps=1500

print("Attack 1b: Sequence Length Stress Test")
print(f"num_pairs={num_pairs}, D={D}, vocab={vocab}, steps={steps}")
print(f"{'seq_len':>8} {'rank':>6} {'acc':>8}  {'time':>6}")
print("-"*40)

results={}
for sl in seq_lens:
    results[sl]={}
    for r in ranks:
        acc,t=run_exp(num_pairs,sl,r,steps=steps,D=D,vocab=vocab)
        results[sl][r]=acc
        print(f"  seq={sl:4d} rank={r:2d} => acc={acc:.3f}  ({t:.0f}s)")

print("\n=== Attack 1b Summary ===")
print(f"{'seq_len':>8} {'rank8':>8} {'full':>8} {'gap':>8}  verdict")
breaks_at=None
for sl in seq_lens:
    r8=results[sl][8]; full=results[sl][32]; gap=r8-full
    verdict="HOLDS" if gap>=-0.02 else "BREAKS"
    if verdict=="BREAKS" and breaks_at is None:
        breaks_at=sl
    print(f"  {sl:6d}  {r8:.3f}    {full:.3f}    {gap:+.3f}    {verdict}")

if breaks_at:
    print(f"\nFinding 1 BREAKS at seq_len={breaks_at}: rank-8 insufficient at longer sequences")
else:
    print("\nFinding 1 HOLDS across all sequence lengths tested")

with open("exp029_results.pkl","wb") as f:
    pickle.dump({"results":results,"num_pairs":num_pairs,
                 "seq_lens":seq_lens,"ranks":ranks,"breaks_at":breaks_at},f)
print("Saved to exp029_results.pkl")
