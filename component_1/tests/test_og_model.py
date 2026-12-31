"""Torch tests for OG-UST (auto-skipped when torch is missing; run on Colab: pytest -q tests/test_og_model.py).
Tiny synthetic encoder -> checks shapes, masking, gate==prior at init, loss formulas vs numpy references, backward, a few optimisation steps."""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
torch = pytest.importorskip('torch')
from torch import nn
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
from og_ontology import load_ontology
from og_model import OGUSTModel, cluster_noisy_or_loss, ontology_supcon, gate_prior_loss, label_init_from_encoder

ONT = load_ontology()


class Tiny(nn.Module):
    def __init__(self, h=16):
        super().__init__(); self.config = SimpleNamespace(hidden_size=h); self.emb = nn.Embedding(64, h); self.lin = nn.Linear(h, h)
    def get_input_embeddings(self): return self.emb
    def forward(self, input_ids, attention_mask): return SimpleNamespace(last_hidden_state=self.lin(self.emb(input_ids)))


class Tok:
    def __call__(self, text, add_special_tokens=False, return_tensors='pt'): return {'input_ids': torch.tensor([[1 + (len(w) % 50) for w in text.split()]])}


def batch(n=4, T=6, seed=0):
    g = torch.Generator().manual_seed(seed); ids = torch.randint(0, 64, (n, T), generator=g); dom = torch.tensor([i % 2 for i in range(n)])
    return ids, torch.ones_like(ids), dom


def model(**kw): torch.manual_seed(0); return OGUSTModel(Tiny(), kw.pop('ont', ONT), label_init=kw.pop('label_init', None), d=8, dropout=0.0, **kw)


def targets(m, dom, p=.3):
    g = torch.Generator().manual_seed(1); return ((torch.rand(len(dom), 27, generator=g) < p) & m.valid_mask(dom)).float()


def test_forward_masking_and_prior_gate():
    ids, am, dom = batch(); m = model(); o = m(ids, am, dom)
    assert o['logits'].shape == (4, 27) and o['gate'].shape == (4, 27) and o['proj'].shape == (4, 27, 128)
    valid = m.valid_mask(dom); assert (o['logits'][~valid] == -20).all() and torch.isfinite(o['logits']).all()
    prior = torch.tensor(ONT.gate_prior, dtype=torch.float32)[None].expand(4, 27)
    assert torch.allclose(o['gate'], prior, atol=1e-5)                      # zero-init gate head => exactly the ontology prior
    phone_row, laptop_row = o['valid'][0], o['valid'][1]; assert phone_row.sum() == 18 and laptop_row.sum() == 21


def test_variants_construct_and_run():
    ids, am, dom = batch(); li = label_init_from_encoder(Tiny(), Tok(), ONT.descriptions)
    assert li.shape == (27, 16)
    for kw in [dict(label_init=li), dict(gate_mode='fixed'), dict(use_uncertainty=False), dict(ont=ONT.flat(), use_ontology=False)]:
        m = model(**kw); o = m(ids, am, dom); assert torch.isfinite(o['logits']).all()
        if kw.get('gate_mode') == 'fixed': assert torch.allclose(o['gate'][0], torch.tensor(ONT.gate_prior, dtype=torch.float32))
    m = model(label_init=li); assert torch.allclose(m.label_vectors(), li, atol=1e-5)   # e_a = li_a at init (leaf = li - cluster mean)


def test_cluster_loss_matches_numpy_noisy_or():
    ids, am, dom = batch(); m = model(); o = m(ids, am, dom); y = targets(m, dom)
    got = float(cluster_noisy_or_loss(o['logits'], y, o['valid'], m.membership).detach())
    z, v, yy, M = o['logits'].detach().numpy(), o['valid'].numpy(), y.numpy(), ONT.membership; tot, cnt = 0., 0
    for b in range(4):
        for c in range(M.shape[0]):
            kids = M[c] & v[b]
            if not kids.any(): continue
            p = np.clip(1 - np.prod(1 - 1 / (1 + np.exp(-z[b][kids]))), 1e-6, 1 - 1e-6); t = float(yy[b][kids].any()); tot += -(t * np.log(p) + (1 - t) * np.log(1 - p)); cnt += 1
    assert abs(got - tot / cnt) < 1e-4


def test_supcon_matches_reference_and_prefers_alignment():
    rng = np.random.default_rng(0); B, L, D = 6, 27, 8
    proj = torch.nn.functional.normalize(torch.tensor(rng.normal(size=(B, L, D)), dtype=torch.float32), dim=-1)
    valid = torch.ones(B, L, dtype=torch.bool); y = torch.tensor((rng.random((B, L)) < .25).astype(np.float32)); sim = torch.tensor(ONT.sim, dtype=torch.float32)
    got = float(ontology_supcon(proj, y, valid, sim, tau=.1))
    pts = [(b, a) for b in range(B) for a in range(L) if y[b, a] > .5]; z = np.stack([proj[b, a].numpy() for b, a in pts]); n = len(pts); losses = []
    S = (z @ z.T) / .1
    for i in range(n):
        den = np.log(sum(np.exp(S[i, j]) for j in range(n) if j != i)); w = np.array([0. if (j == i or pts[j][0] == pts[i][0]) else ONT.sim[pts[i][1], pts[j][1]] for j in range(n)])
        if w.sum() > 0: losses.append(-(w * (S[i] - den)).sum() / w.sum())
    assert abs(got - np.mean(losses)) < 1e-4
    aligned = proj.clone(); centre = torch.nn.functional.normalize(torch.randn(L, D), dim=-1)
    for b in range(B): aligned[b] = torch.nn.functional.normalize(centre + .05 * torch.randn(L, D), dim=-1)    # same aspect => same direction across reviews
    assert float(ontology_supcon(aligned, y, valid, sim, .1)) < got


def test_gate_prior_loss():
    valid = torch.ones(5, 27, dtype=torch.bool); prior = torch.tensor(ONT.gate_prior, dtype=torch.float32)
    assert float(gate_prior_loss(prior[None].expand(5, 27), valid, prior)) < 1e-10
    assert float(gate_prior_loss(torch.full((5, 27), .5), valid, prior)) > 0


def test_backward_and_optimisation_decreases_loss():
    ids, am, dom = batch(8); m = model(); y = targets(m, dom); opt = torch.optim.Adam(m.parameters(), lr=1e-2); first = last = None
    for step in range(25):
        opt.zero_grad(); o = m(ids, am, dom); mask = o['valid'].float()
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(o['logits'], y, reduction='none') * mask).sum() / mask.sum() + .3 * cluster_noisy_or_loss(o['logits'], y, o['valid'], m.membership) + .2 * ontology_supcon(o['proj'], y, o['valid'], m.sim) + .1 * gate_prior_loss(o['gate'], o['valid'], m.gate_prior)
        loss.backward(); opt.step(); first = first if first is not None else float(loss); last = float(loss)
    assert last < first
    for name, p in [('encoder', m.encoder.emb.weight), ('leaf', m.leaf_emb.weight), ('cluster', m.cluster_emb.weight), ('shared', m.shared_mlp[0].weight), ('gate', m.gate_net[2].weight)]: assert p.grad is not None, name
