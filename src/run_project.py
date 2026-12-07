from __future__ import annotations
import argparse, json, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, confusion_matrix
import networkx as nx
import matplotlib.pyplot as plt

SEED = 42
np.random.seed(SEED); random.seed(SEED); torch.manual_seed(SEED)


def load_data(data_dir):
    b = Path(data_dir) / 'MGTAB'
    required = ['features.pt', 'labels_bot.pt', 'edge_index.pt', 'edge_type.pt', 'edge_weight.pt']
    missing = [f for f in required if not (b / f).exists()]
    if missing:
        raise FileNotFoundError(f'Missing MGTAB files in {b}: {missing}')
    X = torch.load(b / 'features.pt', map_location='cpu').float().numpy()
    y = torch.load(b / 'labels_bot.pt', map_location='cpu').long().numpy()
    ei = torch.load(b / 'edge_index.pt', map_location='cpu').long().numpy()
    et = torch.load(b / 'edge_type.pt', map_location='cpu').long().numpy()
    ew = torch.load(b / 'edge_weight.pt', map_location='cpu').float().numpy()
    mask = (et == 0)  # documented follower relation
    return X, y, ei[:, mask], ew[mask]


def unique_nonself_edges(n, edges, weights=None):
    """Remove self-loops and duplicate directed edges deterministically."""
    if weights is None: weights = np.ones(edges.shape[1], dtype=np.float32)
    seen, pairs, vals = set(), [], []
    for i, (u, v) in enumerate(edges.T):
        u, v = int(u), int(v)
        if u == v or (u, v) in seen:
            continue
        seen.add((u, v)); pairs.append((u, v)); vals.append(float(weights[i]))
    clean = np.array(pairs, dtype=np.int64).T if pairs else np.empty((2, 0), dtype=np.int64)
    return clean, np.asarray(vals, dtype=np.float32)


def perturb_edges(n, edges, weights, rate=0.01):
    """Delete rate of existing edges and add the same number of valid new edges."""
    edges, weights = unique_nonself_edges(n, edges, weights)
    rng = np.random.RandomState(SEED); E = edges.shape[1]; k = max(1, int(rate * E))
    removed = rng.choice(E, k, replace=False); keep = np.ones(E, dtype=bool); keep[removed] = False
    changed, changed_w = edges[:, keep], weights[keep]
    existing = set(map(tuple, changed.T)); additions = []
    while len(additions) < k:
        u, v = int(rng.randint(0, n)), int(rng.randint(0, n))
        if u != v and (u, v) not in existing:
            existing.add((u, v)); additions.append((u, v))
    add = np.asarray(additions, dtype=np.int64).T
    return np.hstack([changed, add]), np.r_[changed_w, np.ones(k, dtype=np.float32)], k


def undirected_adjacency(n, edges, weights=None, self_loops=True):
    if weights is None: weights = np.ones(edges.shape[1], dtype=np.float32)
    rows = np.r_[edges[0], edges[1]]; cols = np.r_[edges[1], edges[0]]
    vals = np.r_[weights, weights].astype(np.float32)
    if self_loops:
        rows = np.r_[rows, np.arange(n)]; cols = np.r_[cols, np.arange(n)]; vals = np.r_[vals, np.ones(n, dtype=np.float32)]
    A = torch.sparse_coo_tensor(torch.tensor(np.vstack([rows, cols])), torch.tensor(vals), size=(n, n)).coalesce()
    d = torch.sparse.sum(A, dim=1).to_dense().clamp_min(1e-8); inv = d.pow(-0.5)
    idx = A.indices(); v = A.values() * inv[idx[0]] * inv[idx[1]]
    return torch.sparse_coo_tensor(idx, v, size=A.shape).coalesce()


def graph_features(n, edges, weights):
    out = np.bincount(edges[0], weights=weights, minlength=n); inn = np.bincount(edges[1], weights=weights, minlength=n)
    deg = out + inn
    return np.column_stack([np.log1p(out), np.log1p(inn), np.log1p(deg), out / (deg + 1e-6), inn / (deg + 1e-6)])


class GCN(nn.Module):
    def __init__(self, d, h=64):
        super().__init__(); self.w1 = nn.Linear(d, h); self.w2 = nn.Linear(h, 2)
    def forward(self, x, A): return self.w2(torch.relu(torch.sparse.mm(A, self.w1(x))))


def metrics(y, p):
    pr, re, f1, _ = precision_recall_fscore_support(y, p, average='binary', zero_division=0)
    cm = confusion_matrix(y, p, labels=[0, 1])
    return {'accuracy': float(accuracy_score(y, p)), 'precision': float(pr), 'recall': float(re), 'f1': float(f1),
            'tn': int(cm[0, 0]), 'fp': int(cm[0, 1]), 'fn': int(cm[1, 0]), 'tp': int(cm[1, 1])}


def train_lr(X, y, tr):
    sc = StandardScaler(); Z = sc.fit_transform(X[tr])
    model = LogisticRegression(max_iter=600, solver='lbfgs', class_weight='balanced', random_state=SEED)
    model.fit(Z, y[tr]); return model, sc


def pred_lr(model, sc, X): return model.predict(sc.transform(X))


def train_gcn(X, y, edges, weights, tr, epochs=80):
    # Fit the scaler on training nodes only; the GCN remains transductive through A.
    sc = StandardScaler().fit(X[tr]); xt = torch.tensor(sc.transform(X), dtype=torch.float32)
    A = undirected_adjacency(len(y), edges, weights); yt = torch.tensor(y, dtype=torch.long)
    model = GCN(X.shape[1]); opt = torch.optim.Adam(model.parameters(), lr=.01, weight_decay=5e-4); idx = torch.tensor(tr)
    model.train()
    for _ in range(epochs):
        opt.zero_grad(); loss = F.cross_entropy(model(xt, A)[idx], yt[idx], weight=torch.tensor([1., 2.]))
        loss.backward(); opt.step()
    model.eval(); return model, xt, A


def predict_gcn(model, xt, A): return model(xt, A).argmax(1).detach().numpy()


def poison_labels(y, tr, rate=.10):
    yy = y.copy(); k = max(1, int(rate * len(tr))); chosen = np.random.RandomState(SEED).choice(tr, k, replace=False); yy[chosen] = 1 - yy[chosen]
    return yy, chosen


def validate_training_labels(X, y_poisoned, tr):
    """Remove only the most confident half of OOF disagreements."""
    pred = np.zeros(len(tr), dtype=int); confidence = np.zeros(len(tr), dtype=float)
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for a, b in skf.split(X[tr], y_poisoned[tr]):
        m, s = train_lr(X, y_poisoned, tr[a]); probs = m.predict_proba(s.transform(X[tr[b]]))[:, 1]
        pred[b] = (probs >= .5).astype(int); confidence[b] = np.abs(probs - .5)
    bad = np.where(pred != y_poisoned[tr])[0]
    remove_count = len(bad) // 2  # conservative: do not remove every disagreement
    selected = bad[np.argsort(confidence[bad])[::-1][:remove_count]] if remove_count else np.array([], dtype=int)
    keep = np.ones(len(tr), dtype=bool); keep[selected] = False
    return tr[keep], int(len(selected)), int(len(bad))


def export_gephi_view(n, edges, y, outdir, filename, image_name, title, seed=SEED, max_nodes=1200):
    rng = np.random.RandomState(seed); nodes = np.sort(rng.choice(n, min(max_nodes, n), replace=False)); keep = np.zeros(n, bool); keep[nodes] = True
    m = keep[edges[0]] & keep[edges[1]]; G = nx.DiGraph(); G.add_nodes_from((int(i), {'label': int(y[i]), 'class': 'bot' if y[i] else 'human'}) for i in nodes)
    G.add_edges_from((int(a), int(b)) for a, b in edges[:, m].T); nx.write_gexf(G, Path(outdir) / filename)
    U = G.to_undirected(); comm = list(nx.community.greedy_modularity_communities(U)) if U.number_of_edges() else []
    plt.figure(figsize=(10, 7)); pos = nx.spring_layout(U, seed=seed, k=.15, iterations=30)
    nx.draw_networkx_nodes(U, pos, node_size=10, node_color=['#d62728' if y[i] else '#1f77b4' for i in U.nodes()], alpha=.75)
    nx.draw_networkx_edges(U, pos, width=.15, alpha=.15); plt.title(title); plt.axis('off'); plt.tight_layout(); plt.savefig(Path(outdir) / image_name, dpi=180); plt.close()
    return len(G), G.number_of_edges(), len(comm)


def main(args):
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True); X, y, edges, weights = load_data(args.data); n = len(y)
    tr, te = train_test_split(np.arange(n), test_size=.30, stratify=y, random_state=SEED)
    edges, weights = unique_nonself_edges(n, edges, weights); E = edges.shape[1]
    Xb = np.hstack([X, graph_features(n, edges, weights)])
    changed, changed_w, k = perturb_edges(n, edges, weights)
    clean_lr, sc = train_lr(Xb, y, tr); clean_lp = pred_lr(clean_lr, sc, Xb)
    struct_lp = pred_lr(clean_lr, sc, np.hstack([X, graph_features(n, changed, changed_w)]))
    pois_y, flipped = poison_labels(y, tr, .10); poison_lr, psc = train_lr(Xb, pois_y, tr); poison_lp = pred_lr(poison_lr, psc, Xb)
    defended_tr, discarded, disagreements = validate_training_labels(Xb, pois_y, tr)
    def_lr, dsc = train_lr(Xb, pois_y, defended_tr); def_lp = pred_lr(def_lr, dsc, Xb)
    gcn, xt, A = train_gcn(X, y, edges, weights, tr); clean_gp = predict_gcn(gcn, xt, A)
    struct_gp = predict_gcn(gcn, xt, undirected_adjacency(n, changed, changed_w))
    pgcn, pxt, pA = train_gcn(X, pois_y, edges, weights, tr); poison_gp = predict_gcn(pgcn, pxt, pA)
    dgcn, dxt, dA = train_gcn(X, pois_y, edges, weights, defended_tr); defended_gp = predict_gcn(dgcn, dxt, dA)
    rows = []
    predictions = [('Logistic Regression', 'clean', clean_lp), ('Logistic Regression', 'structural_change', struct_lp), ('Logistic Regression', 'poisoning', poison_lp), ('Logistic Regression + label validation', 'poisoning_defended', def_lp), ('GCN', 'clean', clean_gp), ('GCN', 'structural_change', struct_gp), ('GCN', 'poisoning', poison_gp), ('GCN + label validation', 'poisoning_defended', defended_gp)]
    for model, scenario, p in predictions:
        z = metrics(y[te], p[te]); z.update(model=model, scenario=scenario); rows.append(z)
    df = pd.DataFrame(rows); df.to_csv(out / 'comparison.csv', index=False)
    with open(out / 'experiment_settings.json', 'w') as f:
        json.dump({'seed': SEED, 'nodes': n, 'follower_edges': int(E), 'features': int(X.shape[1]), 'train_size': int(len(tr)), 'test_size': int(len(te)), 'poison_rate': .10, 'poisoned_training_labels': int(len(flipped)), 'structural_edge_changes_each_way': int(k), 'relation': 'follower (edge_type=0)', 'test_labels_used_only_for_final_metrics': True, 'oof_disagreements': disagreements, 'defense_removed_suspicious_training_labels': discarded}, f, indent=2)
    gn, ge, gc = export_gephi_view(n, edges, y, out, 'mgtab_follower_sample.gexf', 'graph_before.png', 'MGTAB follower relation sample (red=bot, blue=human)')
    export_gephi_view(n, changed, y, out, 'mgtab_follower_structural_changed.gexf', 'graph_after.png', 'MGTAB follower relation after 1% valid edge changes')
    plot = df[df.scenario != 'poisoning_defended']
    plt.figure(figsize=(9, 5))
    for model, g in plot.groupby('model'):
        plt.plot(g.scenario, g.f1, marker='o', label=model)
    plt.ylim(.65, .9); plt.ylabel('F1'); plt.xlabel('Scenario'); plt.title('Robustness comparison on the fixed test set'); plt.grid(alpha=.25); plt.legend(); plt.xticks(rotation=15); plt.tight_layout(); plt.savefig(out / 'f1_comparison.png', dpi=180); plt.close()
    pd.DataFrame({'node': te, 'true_label': y[te], 'lr_clean': clean_lp[te], 'lr_structural': struct_lp[te], 'lr_poisoned': poison_lp[te], 'lr_defended': def_lp[te], 'gcn_clean': clean_gp[te], 'gcn_structural': struct_gp[te], 'gcn_poisoned': poison_gp[te], 'gcn_defended': defended_gp[te]}).to_csv(out / 'test_predictions.csv', index=False)
    with open(out / 'communities.txt', 'w') as f: f.write(f'greedy modularity communities on 1200-node follower sample: {gc}\n')
    print(df.to_string(index=False)); print(f'Gephi sample: {gn} nodes/{ge} edges; communities={gc}; OOF disagreements={disagreements}; removed={discarded}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--data', default='../data'); ap.add_argument('--out', default='../results'); main(ap.parse_args())
