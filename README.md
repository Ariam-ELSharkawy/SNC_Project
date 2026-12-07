# Robust Graph-Based Bot Detection in Social Networks

This package implements the Alexandria National University Social Network Computing final project on the official MGTAB dataset.

## Offline setup
1. Download MGTAB from the official repository and unzip it so that `data/MGTAB/{edge_index.pt,edge_type.pt,edge_weight.pt,features.pt,labels_bot.pt}` exists.
2. Install dependencies: `pip install -r requirements.txt`.
3. Run: `python src/run_project.py --data data --out results`.

The code uses only the follower relation (`edge_type=0`), a fixed stratified 70/30 split, a Logistic Regression feature baseline, a two-layer GCN, 1% test-time graph perturbations, 10% training-label poisoning, and a conservative out-of-fold label-validation defense applied to both models. Test labels are used only for final metrics.

Outputs include `comparison.csv`, `experiment_settings.json`, `test_predictions.csv`, two PNG graph views, an F1 comparison plot, and two GEXF files for Gephi.
