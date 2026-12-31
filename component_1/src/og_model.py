"""OG-UST: Ontology-Guided, Uncertainty-aware Selective Transfer model + losses (PyTorch).

NOTE: written without a GPU/torch in the authoring sandbox; tests/test_og_model.py exercises forward/backward
on a tiny synthetic encoder and runs on Colab (see notebooks/03_Main_Training_and_Ablations.ipynb / OGUST_PLAN.md).
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

NEG = -20.0


def _entropy(p):
    p = p.clamp(1e-6, 1 - 1e-6)
    return -(p * p.log() + (1 - p) * (1 - p).log())


class OGUSTModel(nn.Module):
    """review --RoBERTa--> token states --(ontology label queries, cross-attention)--> one context vector per aspect
       --> shared path | domain-private path --> per-aspect logits z_s, z_p
       --> uncertainty-aware aspect-level gate g[b,a] (prior = ontology) --> z = g*z_s + (1-g)*z_p
    """
    def __init__(self, encoder, ont, label_init=None, d=256, dropout=0.2, gate_mode='dynamic', use_uncertainty=True, use_ontology=True):
        super().__init__()
        assert gate_mode in ('dynamic', 'fixed', 'shared')
        self.encoder, self.d, self.gate_mode, self.use_uncertainty, self.use_ontology = encoder, d, gate_mode, use_uncertainty, use_ontology
        h = encoder.config.hidden_size; L, C = ont.n_labels, ont.n_clusters; self.L, self.C = L, C
        self.register_buffer('group_id', torch.tensor(ont.group_id, dtype=torch.long))
        self.register_buffer('cluster_id', torch.tensor(ont.cluster_id, dtype=torch.long))
        self.register_buffer('membership', torch.tensor(ont.membership, dtype=torch.bool))
        self.register_buffer('gate_prior', torch.tensor(ont.gate_prior, dtype=torch.float32))
        self.register_buffer('sim', torch.tensor(ont.sim, dtype=torch.float32))
        # hierarchical label embedding  e_a = leaf_a + cluster_{c(a)} + group_{g(a)}   (structure-aware initialisation)
        self.leaf_emb, self.cluster_emb, self.group_emb = nn.Embedding(L, h), nn.Embedding(C, h), nn.Embedding(3, h)
        nn.init.normal_(self.leaf_emb.weight, std=0.02); nn.init.zeros_(self.cluster_emb.weight); nn.init.zeros_(self.group_emb.weight)
        if label_init is not None:                       # (L,h) from encoder word embeddings of the label descriptions
            with torch.no_grad():
                li = label_init.clone().float()
                if use_ontology:                         # e_a = li_a at init, but cluster table is SHARED by siblings
                    cm = torch.stack([li[self.membership[c]].mean(0) for c in range(C)])
                    self.cluster_emb.weight.copy_(cm); self.leaf_emb.weight.copy_(li - cm[self.cluster_id])
                else:
                    self.leaf_emb.weight.copy_(li)
        self.q_proj, self.k_proj, self.v_proj = nn.Linear(h, d), nn.Linear(h, d), nn.Linear(h, d)
        def mlp(): return nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout))
        self.shared_mlp, self.private_phone, self.private_laptop = mlp(), mlp(), mlp()
        self.score_shared, self.score_private = nn.Linear(h, d), nn.Linear(h, d)          # label-embedding classifiers
        self.bias_shared, self.bias_private = nn.Parameter(torch.zeros(L)), nn.Parameter(torch.zeros(L))
        n_feat = 3  # keep identical gate capacity in uncertainty ablation
        self.gate_net = nn.Sequential(nn.Linear(2 * d + n_feat, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        nn.init.zeros_(self.gate_net[2].weight); nn.init.zeros_(self.gate_net[2].bias)   # starts EXACTLY at the ontology prior
        self.proj_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 128))     # for ontology-weighted SupCon
        self.drop = nn.Dropout(dropout)

    # ------------------------------------------------------------------ helpers
    def label_vectors(self):
        e = self.leaf_emb.weight
        if self.use_ontology: e = e + self.cluster_emb(self.cluster_id) + self.group_emb(self.group_id)
        return e                                                                    # (L,h)

    def valid_mask(self, domain_id):                                                  # (B,L) bool; 0 phone, 1 laptop
        g = self.group_id[None, :]; d = domain_id[:, None]
        return (g == 0) | ((g == 1) & (d == 0)) | ((g == 2) & (d == 1))

    def forward(self, input_ids, attention_mask, domain_id):
        H = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state      # (B,T,h)
        lv = self.label_vectors()                                                                  # (L,h)
        q, k, v = self.q_proj(lv), self.k_proj(H), self.v_proj(H)                                  # (L,d) (B,T,d) (B,T,d)
        scores = torch.einsum('ld,btd->blt', q, k) / math.sqrt(self.d)
        scores = scores.masked_fill(attention_mask[:, None, :] == 0, -1e4)
        ctx = torch.einsum('blt,btd->bld', torch.softmax(scores, -1), v) + q[None]                  # (B,L,d)
        ctx = self.drop(ctx)
        shared = self.shared_mlp(ctx)
        private = torch.where(domain_id[:, None, None] == 0, self.private_phone(ctx), self.private_laptop(ctx))
        u, w = self.score_shared(lv), self.score_private(lv)                                       # (L,d)
        z_s = (shared * u[None]).sum(-1) / math.sqrt(self.d) + self.bias_shared
        z_p = (private * w[None]).sum(-1) / math.sqrt(self.d) + self.bias_private
        prior_logit = torch.logit(self.gate_prior.clamp(1e-3, 1 - 1e-3))[None, :]                   # (1,L)
        if self.gate_mode == 'shared':
            gate = torch.ones_like(z_s)
        elif self.gate_mode == 'fixed':
            gate = self.gate_prior[None, :].expand_as(z_s)
        else:
            feats = [shared, private]
            if self.use_uncertainty:                                                               # model-uncertainty cues, no gradient
                ps, pp = torch.sigmoid(z_s).detach(), torch.sigmoid(z_p).detach()
                feats.append(torch.stack([(ps - pp).abs(), _entropy(ps), _entropy(pp)], -1))
            else:
                feats.append(torch.zeros((*z_s.shape, 3), device=z_s.device, dtype=z_s.dtype))
            gate = torch.sigmoid(self.gate_net(torch.cat(feats, -1)).squeeze(-1) + prior_logit)    # (B,L)
        logits = gate * z_s + (1 - gate) * z_p
        valid = self.valid_mask(domain_id)
        logits = torch.where(valid, logits, torch.full_like(logits, NEG))
        return {'logits': logits, 'gate': gate, 'valid': valid, 'proj': F.normalize(self.proj_head(shared), dim=-1), 'z_shared': z_s, 'z_private': z_p}


# ------------------------------------------------------------------ losses
def cluster_noisy_or_loss(logits, y, valid, membership):
    """Hierarchy-consistency auxiliary loss: P(cluster present) = noisy-OR of its child aspects (domain-valid only).
    Gives rare leaves (e.g. 'motherboard') extra supervision through their cluster."""
    sp = F.softplus(logits) * valid.float()                                   # -log(1-p) per aspect
    log1m = -(sp[:, None, :] * membership[None].float()).sum(-1)              # (B,C)  log P(no child present)
    p_c = (1 - torch.exp(log1m)).clamp(1e-6, 1 - 1e-6)
    t = ((y[:, None, :] * valid[:, None, :].float() * membership[None].float()).sum(-1) > 0).float()
    has_valid = ((membership[None] & valid[:, None, :]).any(-1)).float()      # cluster has >=1 legal child for this domain
    loss = -(t * p_c.log() + (1 - t) * (1 - p_c).log()) * has_valid
    return loss.sum() / has_valid.sum().clamp_min(1.0)


def ontology_supcon(proj, y, valid, sim, tau=0.1):
    """Ontology-weighted supervised contrastive loss on aspect-level shared embeddings.
    Anchors/candidates = every (review, aspect) positive. Weight w_ij:
      same aspect, different review -> 1 (cross-domain pairs included automatically for COMMON aspects)
      different aspect, same cluster/group -> sim[a,a'] (<1: soft positives = ontology-guided alignment)
      same review -> 0 (co-occurrence is not semantic similarity); everything else stays in the denominator as negatives."""
    sel = (y > 0.5) & valid
    idx = sel.nonzero(as_tuple=False)
    if idx.shape[0] < 2: return proj.sum() * 0.0
    z = proj[idx[:, 0], idx[:, 1]]; lab, rev = idx[:, 1], idx[:, 0]
    n = z.shape[0]; eye = torch.eye(n, dtype=torch.bool, device=z.device)
    logits = (z @ z.t() / tau).masked_fill(eye, -1e4)
    logprob = logits - torch.logsumexp(logits, 1, keepdim=True)
    w = sim[lab[:, None], lab[None, :]].masked_fill(rev[:, None] == rev[None, :], 0.0).masked_fill(eye, 0.0)
    denom = w.sum(1); ok = denom > 0
    if not ok.any(): return proj.sum() * 0.0
    loss = -(w * logprob.masked_fill(eye, 0.0)).sum(1)[ok] / denom[ok]
    return loss.mean()


def gate_prior_loss(gate, valid, prior):
    """Anchor the BATCH-MEAN gate of each aspect to its ontology prior; per-review deviations stay free (dynamic)."""
    v = valid.float(); cnt = v.sum(0); ok = cnt > 0
    gbar = (gate * v).sum(0) / cnt.clamp_min(1.0)
    return ((gbar - prior) ** 2)[ok].mean() if ok.any() else gate.sum() * 0.0


def label_init_from_encoder(encoder, tokenizer, descriptions, device='cpu'):
    """(L,h): mean of the encoder's WORD embeddings of each label description (semantic initialisation)."""
    emb = encoder.get_input_embeddings(); rows = []
    with torch.no_grad():
        for text in descriptions:
            ids = tokenizer(' ' + text, add_special_tokens=False, return_tensors='pt')['input_ids'].to(device)   # leading space = word-initial BPE
            rows.append(emb(ids).mean(1).squeeze(0))
    return torch.stack(rows).cpu()
