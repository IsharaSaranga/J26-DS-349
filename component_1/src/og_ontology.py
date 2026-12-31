"""Semantic aspect ontology for OG-UST (numpy only; no torch needed)."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
GROUP_NAMES = ['COMMON', 'PHONE_SPECIFIC', 'LAPTOP_SPECIFIC']
DOMAIN_TO_SPECIFIC = {'phone': 1, 'laptop': 2}


@dataclass
class Ontology:
    labels: list            # leaf names, same order as train_final.LABELS
    group_id: np.ndarray    # (L,) 0 common, 1 phone, 2 laptop
    clusters: list          # cluster names
    cluster_id: np.ndarray  # (L,)
    descriptions: list      # (L,) text
    sim: np.ndarray         # (L, L) soft similarity, diag = 1
    gate_prior: np.ndarray  # (L,) prior weight of the shared path
    membership: np.ndarray  # (C, L) bool

    @property
    def n_labels(self): return len(self.labels)

    @property
    def n_clusters(self): return len(self.clusters)

    def valid_mask(self, domains):
        """(N, L) bool: label is legal for the review's category (same rule as train_final.mask_for)."""
        out = np.zeros((len(domains), self.n_labels), dtype=bool)
        for i, d in enumerate(domains):
            out[i] = (self.group_id == 0) | (self.group_id == DOMAIN_TO_SPECIFIC[d])
        return out

    def flat(self):
        """Ablation: remove ontology knowledge (no clusters, identity similarity, uniform gate prior).
        Domain-validity (group ids) is kept: it is a data constraint, not ontology knowledge."""
        L = self.n_labels
        return Ontology(self.labels, self.group_id, [f'LEAF_{l}' for l in self.labels], np.arange(L),
                        self.descriptions, np.eye(L), np.full(L, 0.5), np.eye(L, dtype=bool))

    def shuffled(self, seed=9182):
        """Capacity-matched semantic control: preserve cluster sizes and label descriptions."""
        rng=np.random.default_rng(seed)
        ids=rng.permutation(self.cluster_id)
        sim=np.eye(self.n_labels)
        same=self.sim[(self.cluster_id[:,None]==self.cluster_id[None,:]) & ~np.eye(self.n_labels,dtype=bool)]
        cross=self.sim[(self.cluster_id[:,None]!=self.cluster_id[None,:]) & (self.group_id[:,None]==self.group_id[None,:])]
        for i in range(self.n_labels):
            for j in range(self.n_labels):
                if i!=j: sim[i,j]=float(same[0]) if ids[i]==ids[j] else float(cross[0]) if len(cross) and self.group_id[i]==self.group_id[j] else 0.
        prior=self.gate_prior.copy()
        # Preserve common priors; assign specific prior according to randomized sibling structure.
        for i,g in enumerate(self.group_id):
            if g: prior[i]=.35 if np.any((ids==ids[i]) & (self.group_id==0)) else .1
        mem=np.zeros_like(self.membership); mem[ids,np.arange(self.n_labels)]=True
        return Ontology(self.labels,self.group_id,self.clusters,ids,self.descriptions,sim,prior,mem)


def load_ontology(path=None, taxonomy_path=None):
    path = Path(path or ROOT / 'taxonomy/ontology_v1.yaml')
    taxonomy_path = Path(taxonomy_path or ROOT / 'taxonomy/aspect_taxonomy_v0_2.yaml')
    ont = yaml.safe_load(path.read_text())
    tax = yaml.safe_load(taxonomy_path.read_text())['groups']
    labels = sum([tax[g] for g in GROUP_NAMES], [])
    group_id = np.array([GROUP_NAMES.index(g) for g in GROUP_NAMES for _ in tax[g]])
    cluster_of = {}
    for c, spec in ont['clusters'].items():
        for a in spec['aspects']:
            if a in cluster_of: raise ValueError(f'aspect {a} is in two clusters')
            cluster_of[a] = c
    if set(cluster_of) != set(labels):
        raise ValueError(f'ontology/taxonomy mismatch: {set(cluster_of) ^ set(labels)}')
    if set(ont['descriptions']) != set(labels): raise ValueError('descriptions must cover all labels')
    clusters = list(ont['clusters'])
    cluster_id = np.array([clusters.index(cluster_of[l]) for l in labels])
    L, C = len(labels), len(clusters)
    s_cluster, s_group = ont['similarity']['same_cluster'], ont['similarity']['same_group']
    sim = np.zeros((L, L))
    for i in range(L):
        for j in range(L):
            sim[i, j] = 1. if i == j else s_cluster if cluster_id[i] == cluster_id[j] else s_group if group_id[i] == group_id[j] else 0.
    gp = ont['gate_prior']; prior = np.zeros(L)
    for i in range(L):
        if group_id[i] == 0: prior[i] = gp['common']
        else:
            sibling = any(group_id[j] == 0 and cluster_id[j] == cluster_id[i] for j in range(L))
            prior[i] = gp['specific_with_common_sibling'] if sibling else gp['specific_isolated']
    membership = np.zeros((C, L), dtype=bool)
    membership[cluster_id, np.arange(L)] = True
    return Ontology(labels, group_id, clusters, cluster_id, [ont['descriptions'][l] for l in labels], sim, prior, membership)
