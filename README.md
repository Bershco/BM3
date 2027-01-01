# BM3 — Learning when images matter more than text

A shopper might choose a jacket by its cut and a charger by its specifications. Can a recommender learn how much to trust the photo and the description **for each item**?

We reproduced BM3, a self-supervised recommendation model, and added a small neural network that learns two weights per item. In our experiments, the largest difference appeared on Clothing. On Baby, the two models performed almost identically.

## What changed in the rankings?

Relative differences against **our reproduced BM3 baseline** on four Amazon Reviews datasets, averaged across seeds. These are exploratory results. We selected the reported configuration using test scores, which can inflate the observed gains.

| Dataset | Recall@10 | Recall@20 | NDCG@10 | NDCG@20 |
| --- | ---: | ---: | ---: | ---: |
| Clothing | +7.53% | +7.21% | +7.81% | +7.64% |
| Sports | +6.13% | +5.66% | +7.14% | +6.62% |
| Electronics | +5.11% | +4.79% | +5.18% | +5.04% |
| Baby | +0.21% | +0.61% | +0.46% | +0.64% |

Recall@10 measures the share of relevant items found in the first ten recommendations. NDCG rewards placing relevant items closer to the top. On Clothing, mean Recall@10 went from 0.0412 to 0.0442. The percentages use unrounded means.

[Scores and variation across seeds](results/bm3_results_long.csv) · [Configuration summaries](results/bm3_seed_aggregated_results.csv) · [Reported tests](results/bm3_significance.csv)

## How it works

[Original BM3](https://arxiv.org/abs/2207.05969) learns from a graph connecting users to items they interacted with. It aligns representations of users, items, images and text using dropout to create additional training views. It can learn without explicitly sampling negative items.

**Our extension** feeds the image and description directly into the item representation used for ranking. The gate sees both projected features and produces two nonnegative weights that sum to one. The same item receives the same weights for every user.

```text
Description → text projection  ─┐
                                ├→ concatenate → linear layer → softmax → two weights
Photo       → image projection ─┘                                           │
                                                                           ▼
Graph embedding + item ID embedding   +   λ × (w_text × text + w_image × image)
                                      ↓
                             Item used for ranking
```

The gate decides **which feature to emphasize**. A separate scalar, `mm_weight` (λ), controls how much the combined content changes the graph representation. With the default fixed-weight configuration, λ = 0 disables the added branch.

We also tried learning the balance between the graph and combined content with a second gate. It showed no consistent benefit over the fixed weight in these experiments, so the simpler version is the default. See [the model](src/models/bm3.py) and [its settings](src/configs/model/BM3.yaml).

## How to interpret the comparison

The [trainer](src/common/trainer.py) selects an epoch using [validation Recall@20](src/configs/overall.yaml) and records its corresponding test scores. The [run summary](src/utils/quick_start.py) can also rank configurations by test score within a sweep.

Separately, the [analysis script](analysis/bm3_make_summary_from_split_logs.py) chooses the adapter configuration with the highest **mean test Recall@10** per dataset. It reuses that configuration for both the table and the significance tests. The nominal tests favor the adapter on Clothing, Sports and Electronics. Baby is inconclusive. Those tests do not account for configuration selection. A stronger comparison would select both models on validation data, freeze the choices and evaluate on untouched examples.

## Run a single experiment

1. Set up an isolated Python environment. [requirements.txt](requirements.txt) pins PyTorch 1.11.0. The original Linux run recorded Python 3.7.12, PyTorch 1.13.1+cu117 and CUDA 11.7 on an RTX 6000 Ada. The pins and recorded runtime differ. Both are historical references. Before any run, check [PyTorch security advisories](https://github.com/pytorch/pytorch/security/advisories), use a patched build in an isolated environment and verify compatibility with this code. Load only trusted checkpoints. A modern environment has yet to be validated against these results.
2. Prepare the interaction splits and aligned image and text features using the [preprocessing guide](data/README.md). For Baby, place `baby.inter`, `image_feat.npy` and `text_feat.npy` under `data/baby/`. Other dataset IDs are `clothing`, `sports` and `elec`. See the [dataset settings](src/configs/dataset).
3. Start in the repository root. The entry point resolves data and configuration paths from `src/`.

```bash
python -c "import numpy, pandas, scipy, torch, yaml; print(torch.__version__)"
cd src
python main.py --dataset baby --seed 999 --mm_weight 0
python main.py --dataset baby --seed 999 --mm_weight 1
```

This illustrates the two model paths with the same seed. The full study involved multiple configurations and seeds. [Experiment scripts](scripts), [configuration tables](configs) and [analysis tools](analysis) document the workflow. Cluster paths and log locations are environment-specific.

## Credits

Project by Roee Hersco and Yonatan Baruch Baruch at Ben-Gurion University of the Negev. Built on [Zhou et al.'s BM3 implementation](https://github.com/enoche/BM3). See the [license](LICENSE).
