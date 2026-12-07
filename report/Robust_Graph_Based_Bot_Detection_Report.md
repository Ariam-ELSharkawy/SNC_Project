# Robust Graph-Based Bot Detection in Social Networks

**Course:** Social Network Computing | Cybersecurity  
**University:** Alexandria National University  
**Implementation:** Python + Gephi  
**Dataset:** MGTAB, official offline copy  
**Random seed:** 42

> **Submission note:** Replace the six placeholder member rows in Section 10 with the actual names and IDs before submission.

## 1. Problem and objective

The objective is to build a bot detector that remains useful when the graph structure changes at test time or when some training labels are unreliable. The project compares a graph-feature baseline based on Logistic Regression with a graph convolutional network (GCN), then evaluates structural evasion, training-label poisoning, and one defense against poisoned labels.

All experiments were run on an offline copy of MGTAB. No live accounts, APIs, or detection systems were contacted.

## 2. Dataset and graph construction

MGTAB is a graph-based Twitter account detection benchmark containing 10,199 expert-annotated users and seven user-to-user relationship types [1]. The official repository reports 7,451 human accounts and 2,748 bot accounts. The seven relations are follower, friend, mention, reply, quoted, URL co-occurrence, and hashtag co-occurrence [1]. The original paper explains that the first five are explicit user relationships, while URL and hashtag relations are implicit co-occurrence relationships [2].

This project uses only the documented **follower** relation (`edge_type = 0`). This choice follows the project instruction to use one documented relationship type and avoids treating co-occurrence as a literal follow relationship. The official tensor files were loaded locally:

- Nodes: 10,199.
- Follower edges: 308,120 directed edges.
- Node features: 788 dimensions.
- Labels: `0 = human`, `1 = bot`.
- Fixed stratified split: 7,139 training nodes and 3,060 test nodes.

For the GCN, the follower graph is symmetrized for message passing and self-loops are added. The normalized adjacency is \(\hat A = D^{-1/2}(A+I)D^{-1/2}\). For the Logistic Regression baseline, the 788 node features are concatenated with five recomputed follower-graph features: log in-degree, log out-degree, log total degree, out-degree ratio, and in-degree ratio.

## 3. Experimental protocol

The split is fixed with `random_state = 42` and is reused in every experiment. Test labels are never used to fit, select, or retrain a model; they are used only once for the final metrics and confusion matrices.

### 3.1 Clean training

The Logistic Regression model is trained on the feature matrix and the clean training labels. The GCN is a two-layer model:

\[
H = ReLU(\hat A X W_1), \qquad Z = \hat A H W_2.
\]

It is trained with cross-entropy on training nodes only. The reported positive class is the bot class.

### 3.2 Structural robustness

To model test-time structural evasion, a local copy of the follower graph is changed. One percent of the follower edges are removed and the same number of random edges are added, producing 3,081 deletions and 3,081 additions. The trained Logistic Regression and GCN parameters remain fixed. Graph features and the GCN adjacency are recalculated on the changed graph, and the same test accounts are evaluated.

### 3.3 Training-data robustness

To model label poisoning, 10% of the training labels are flipped at random. This changes 713 training labels while leaving every test label and every test account unchanged. Both models are retrained on the poisoned training set and evaluated on the original clean test set.

### 3.4 Defense

The defense is training-label validation. A five-fold out-of-fold Logistic Regression procedure predicts each training account without training on that account's fold. Labels that disagree with the out-of-fold prediction are treated as suspicious; only the most confident half of disagreements are removed from the poisoned training set before retraining. The same defended training subset is evaluated with both Logistic Regression and GCN. This is a conservative validation defense, not proof that any account is malicious or that every disagreement is an annotation error.

## 4. Results

The following metrics are computed on the fixed 3,060-node test set. Precision, recall, and F1 refer to the bot class.

| Model | Scenario | Accuracy | Precision | Recall | F1 | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | Clean | 0.901 | 0.777 | 0.885 | **0.827** | 2,027 | 209 | 95 | 729 |
| Logistic Regression | 1% structural change | 0.899 | 0.776 | 0.880 | **0.825** | 2,027 | 209 | 99 | 725 |
| Logistic Regression | 10% label poisoning | 0.828 | 0.628 | 0.892 | **0.737** | 1,800 | 436 | 89 | 735 |
| Logistic Regression + label validation | Poisoning defended | 0.863 | 0.693 | 0.881 | **0.776** | 1,915 | 321 | 98 | 726 |
| GCN | Clean | 0.875 | 0.767 | 0.772 | **0.770** | 2,043 | 193 | 188 | 636 |
| GCN | 1% structural change | 0.849 | 0.717 | 0.725 | **0.721** | 2,000 | 236 | 227 | 597 |
| GCN | 10% label poisoning | 0.833 | 0.654 | 0.805 | **0.722** | 1,886 | 350 | 161 | 663 |
| GCN + label validation | Poisoning defended | 0.829 | 0.640 | 0.836 | **0.725** | 1,848 | 388 | 135 | 689 |

![F1 comparison](../results/f1_comparison.png)

### Interpretation of the confusion matrices

The clean Logistic Regression result has 209 false positives and 95 false negatives. After the structural change, false positives remain 209 and false negatives increase by four. This corresponds to a small F1 decrease from 0.827 to 0.825, so the feature baseline is relatively stable under this particular 1% valid random graph perturbation.

The GCN is more sensitive to the same structural change: its F1 decreases from 0.770 to 0.721, while false negatives increase from 188 to 227. This is expected because the GCN directly uses graph neighborhoods during message passing, so changing edges changes the information propagated to many nodes.

Label poisoning affects both models more strongly than the 1% structural perturbation. The Logistic Regression F1 falls from 0.827 to 0.737 and its false positives rise from 209 to 436. The label-validation defense improves poisoned-data F1 to 0.776 and reduces false positives to 321. For GCN, the defended F1 is 0.725 versus 0.722 without the defense. The defense does not fully recover the clean result, which is appropriate: a validation model can itself be imperfect and cannot reconstruct the true labels with certainty.

Under this controlled setup, Logistic Regression is the more robust model. It has the best clean F1 and the smallest structural-change degradation. The GCN still provides a meaningful graph-based comparison, but its performance is more dependent on the stability of the graph used for propagation.

## 5. Graph visualization and communities

A 1,200-node sample of the follower graph was exported to Gephi as `mgtab_follower_sample.gexf`. The same sampled-node procedure was applied after the 1% structural change and exported as `mgtab_follower_structural_changed.gexf`. Nodes contain the offline bot/human class for visualization only; the class is not used to train Gephi or to alter the evaluation split.

![Graph before structural change](../results/graph_before.png)

![Graph after structural change](../results/graph_after.png)

Greedy modularity community detection was run on the sampled undirected visualization graph. The sample contained 597 detected communities. This count is sample-dependent and should not be interpreted as the number of communities in the complete MGTAB network. The full community output is stored in `results/communities.txt`.

## 6. Limitations and false positives

A bot label is a dataset annotation, not proof of malicious behavior. An account may be automated but benign, human-operated but coordinated, or mislabeled because its observable behavior is ambiguous. Therefore, false positives must not be interpreted as confirmed malicious accounts.

The experiment uses one relation type, one fixed split, one random structural perturbation policy, and one poisoning rate. Different relations, perturbation budgets, poisoning strategies, seeds, and temporal splits may produce different rankings. The GCN implementation is intentionally compact and is not a claim that it is the best possible GNN architecture. The sample exported for Gephi is for visualization and community inspection, not a replacement for evaluation on all nodes.

The validation procedure found 1,745 out-of-fold disagreements and removed the most confident half, 872 training examples, in this run. This is deliberately conservative but also shows a risk: a defense that removes too many legitimate hard examples can introduce selection bias. A production system would need repeated seeds, calibration, temporal validation, human review, and explicit fairness checks.

## 7. Reproducibility

From the project root:

```bash
pip install -r requirements.txt
python src/run_project.py --data data --out results
```

The run creates `comparison.csv`, `experiment_settings.json`, `test_predictions.csv`, `graph_before.png`, `graph_after.png`, `f1_comparison.png`, `mgtab_follower_sample.gexf`, `mgtab_follower_structural_changed.gexf`, and `communities.txt`. The official MGTAB archive is stored under `data/MGTAB.zip` in the accompanying offline package. If the archive is downloaded separately, extract the six tensor files under `data/MGTAB/`.

## 8. Gephi instructions

Open `results/mgtab_follower_sample.gexf` in Gephi. Use `class` or `label` for node color, run a layout such as ForceAtlas 2, and use the Statistics panel for Modularity. Repeat with `mgtab_follower_structural_changed.gexf` to compare the graph after perturbation. Do not interpret the visual layout as a causal explanation of bot behavior.

## 9. Conclusion

The experiments support three conclusions. First, the Logistic Regression graph-feature baseline performed better than the compact GCN on this fixed MGTAB follower-graph setup. Second, the 1% random structural change had a limited effect on the baseline but a larger effect on the GCN, confirming that direct neighborhood aggregation is more exposed to edge changes. Third, label poisoning was more damaging than the tested structural perturbation for Logistic Regression, and out-of-fold training-label validation recovered part of the lost F1 without using test labels during training.

## 10. Members and contributions

Replace the placeholders below with the actual group information.

| Member | Student ID | Contribution |
|---|---:|---|
| Ariam Elsharkawy Ahmed Elhais | 2305128 | Dataset preparation, graph construction, and Gephi export |
| Habiba Abdelmonem Soliman | 2305094 | Logistic Regression, GCN, and robustness experiments |
| Alaa Eldin Ahmed | 2305107 | Defense evaluation, report writing, and presentation |

## References

[1]: https://github.com/GraphDetec/MGTAB "Official MGTAB repository and dataset documentation"

[2]: https://arxiv.org/html/2301.01123v2 "MGTAB: A Multi-Relational Graph-Based Twitter Account Detection Benchmark"

[3]: https://ieee-dataport.org/documents/mgtab "IEEE DataPort MGTAB record"
