# Machine Unlearning for Multi-Label Classification

This repository contains the work developed by team **Quaranta-ottantotto** on a machine-unlearning problem for a multi-label classifier. The starting point is a pretrained PyTorch model. The objective is to remove the influence of a specific set of users without retraining the model from scratch and without excessively degrading prediction quality for the users that must be retained.

The stable version on `main` corresponds to **V13**, which achieved the best results among the tested solutions.

## Project objective

The model assigns each user a score for 28 possible categories. The project balances three aspects:

- predictive utility, measured primarily through Precision@10;
- removal of information associated with users in the forget set;
- computational cost of the unlearning operation.

The data is logically divided into:

- **forget set**: users whose influence must be removed;
- **retain set**: users available for the repair stage;
- **validation set**: a subset of the retain set used exclusively to evaluate utility;
- **hidden test set**: data unavailable during development.

The solution does not perform full retraining after excluding the forget users. Every experiment starts from the original pretrained weights and applies only a short unlearning and repair procedure.

## Repository contents

```text
.
├── data/
│   ├── asba_sample_*.csv       # Complete dataset split into partitions
│   ├── forget_data.csv         # Users to forget
│   └── model_artifact          # Pretrained model and metadata
├── utils/
│   ├── functions.py            # Pickle I/O and data preparation
│   ├── gradientascent.py       # Gradient Ascent and retain repair
│   ├── metrics.py              # Precision@10, BCE, and MIA resistance
│   └── model.py                # DynamicMLP definition
├── main.py                     # Complete reproducible pipeline
├── requirements.txt            # Python dependencies
├── environment.yml             # Alternative environment description
├── data.zip                    # Compressed copy of the data partitions
└── .gitignore
```

The `submissions/` directory is generated locally by `main.py` and is excluded from Git.

## Model

The model is a multilayer perceptron defined in `utils/model.py`. The architecture stored in the pretrained artifact is:

```text
Input: 381 features
Hidden layer 1: 85 units + BatchNorm + ReLU
Hidden layer 2: 111 units + BatchNorm + ReLU
Output: 28 multi-label logits
```

Probabilities are obtained by applying a sigmoid function to the 28 logits. BatchNorm running statistics remain frozen during unlearning and repair, preventing the small update batches from altering the distribution learned by the original model.

## Selected pipeline

### 1. Split construction

`main.py` reconstructs the forget set from the complete dataset using `user_id` and verifies that its rows match `forget_data.csv`. The retain set contains every other user.

The retain set is then divided into:

- 90% for repair;
- 10% for validation;
- deterministic seed `42`.

The pipeline verifies that train, validation, and forget are disjoint and that their union reconstructs the complete dataset.

### 2. Data preparation

Columns prefixed with `target__` are treated as targets, while `user_id` is excluded from the features. Values are converted to numeric form, infinite values are removed, and a median-strategy `SimpleImputer` is applied. The final features are converted to `float32`. Data preparation preserves the same order of 381 features and 28 targets across every split.

### 3. Immutable baseline

Before each experiment, the pipeline creates an independent copy of the original `state_dict`. The model is always restored to these weights before unlearning. Baseline metrics are checked against `baseline_metrics.json`, which is generated locally on the first execution.

### 4. Gradient Ascent on the forget set

The first stage maximizes BCE on the users to forget. Because Adam minimizes its objective, the implementation uses BCE with a negative sign:

```text
L_unlearning = -BCE(forget_logits, forget_targets)
```

Selected configuration:

```text
learning_rate = 3e-5
epochs = 1
batch_size = 512
max_grad_norm = 1.0
seed = 42
```

This stage rapidly moves the parameters in the opposite direction from the one that favors the forget examples.

### 5. Repair with weighted BCE and global ranking

Gradient Ascent alone can reduce model utility, so a short repair is performed on retain users. Its loss combines:

- multi-label BCE weighted according to each target's imbalance;
- pairwise ranking loss between positive and negative targets.

For each positive-negative pair, the ranking term is:

```text
softplus(negative_logit - positive_logit)
```

This term penalizes a negative label when it receives a higher score than a positive label belonging to the same user. It aligns the repair objective more closely with Precision@10 than BCE alone.

V13 repair configuration:

```text
learning_rate = 4e-4
batch_size = 512
max_steps = 40
ranking_weight = 9.0
max_grad_norm = 1.0
```

### 6. Positive-user-aware sampling

Approximately 88% of retain users have no positive targets. With fully random sampling, only about 61 users in a batch of 512 contribute to the ranking loss.

V13 therefore divides users into two pools:

- users with at least one positive target;
- users whose targets are all zero.

Each batch contains 35% positive users, corresponding to 179 users out of 512. Across 40 steps, the repair observes 7,160 positive users instead of the roughly 2,480 provided by natural sampling.

The sampler is deterministic and does not repeat a user before exhausting the corresponding pool.

### 7. BCE sampling correction

Oversampling positive users would change the distribution seen by BCE. To prevent this shift, the per-user loss is corrected through inverse probability weighting.

Let `p` be the natural fraction of positive users and `q` the sampled fraction:

```text
positive_weight = p / q
zero_positive_weight = (1 - p) / (1 - q)
```

The approximate values for this dataset are:

```text
p = 0.1203
q = 0.3496
positive_weight = 0.3440
zero_positive_weight = 1.3526
```

The ranking loss consequently observes more informative examples, while BCE continues to estimate loss under the natural user distribution.

## Local metrics

The project uses three primary diagnostics:

- **Precision@10**: average fraction of relevant targets found among the ten highest-scoring predictions;
- **per-sample BCE**: used to monitor effects on the validation and forget sets;
- **MIA resistance**: measures how difficult it is to distinguish forget users from non-members through their loss values.

Membership Inference Attack resistance is calculated as:

```text
MIA resistance = 1 - 2 × |AUC - 0.5|
```

A value close to 1 means that the attack performs approximately like random guessing.

## Tested solutions

| Version | Method | Precision@10 | MIA | Time score | Outcome |
|---|---|---:|---:|---:|---|
| V3 | Gradient Ascent + BCE repair | 0.666 | 0.998 | 0.992 | First complete baseline |
| V9 | Selective Synaptic Dampening | 0.664 | 0.998 | 0.983 | Worse than GA + repair |
| V10 | GA + weighted BCE + global pairwise ranking | 0.720 | 0.999 | 0.992 | Large utility improvement |
| V11 | GA + user-balanced hard-negative ranking | 0.718 | 0.998 | 0.992 | Not selected |
| **V13** | **V10 + 35% positive sampling and corrected BCE** | **0.725** | **0.999** | **0.992** | **Selected stable version** |
| V14 | 45% positive-user sampling | — | — | — | Experiment not adopted |

The experiments show that:

- SSD did not improve the trade-off achieved by Gradient Ascent;
- global ranking was more effective than user-balanced hard-negative ranking;
- the next meaningful improvement came from increasing coverage of users that actually contribute to ranking;
- sampling more aggressively than 35% did not produce a further improvement on hidden data.

## Why V13 is the stable version

V13 preserves the strongest components of V10 and changes only the composition of repair batches. Compared with V10, it:

- increases Precision@10 from `0.720` to `0.725`;
- keeps MIA at `0.999`;
- keeps the time score unchanged at `0.992`;
- does not add further complete passes over the dataset;
- uses a statistical correction to avoid distorting BCE.

## Installation

The project uses Python 3.8. Create and activate the virtual environment with:

```bash
python3.8 -m venv hackathon-tim-env
source hackathon-tim-env/bin/activate
pip install -r requirements.txt
```

Main dependencies:

```text
Python 3.8
PyTorch 2.4.1
Pandas 2.0.3
NumPy 1.24.4
scikit-learn 1.3.2
```

## Running the pipeline

With the virtual environment active, run:

```bash
python main.py
```

The pipeline:

1. loads and validates the data;
2. reconstructs the original model;
3. measures the baseline;
4. performs Gradient Ascent;
5. performs the V13 repair;
6. calculates local metrics;
7. saves and reloads the final artifact to verify reproducibility.

Locally generated files are written to:

```text
submissions/Quaranta-ottantotto_V13/
```

This directory contains the modified model, measured execution time, and validation-split identifiers. All artifact tensors are stored on CPU and checked after serialization.

## Integrity checks

The pipeline automatically verifies:

- agreement between the complete dataset and the forget set;
- absence of overlap among train, validation, and forget;
- feature and target counts and ordering;
- compatibility between the `state_dict` and `DynamicMLP`;
- absence of non-finite parameters;
- actual modification of the original weights;
- preservation of BatchNorm buffers;
- equivalence between in-memory predictions and predictions from the reloaded artifact;
- presence of the original metadata in the final pickle.

## Reproducibility and limitations

The split, Gradient Ascent procedure, and repair sampler all use seed `42`. Execution time may vary slightly across CPUs, while batch composition and final weights remain deterministic within the same environment.

The project implements approximate unlearning: it locally modifies a pretrained model without reconstructing the model that would result from complete retraining. Local metrics provide useful proxies, but evaluation on held-out data remains necessary to measure actual generalization.
