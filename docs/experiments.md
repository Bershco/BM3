# Comparing BM3 with adaptive modality weighting

[Back to the overview](../README.md)

## Ranking results

For each user, **Recall@10** measures the fraction of relevant items found in the first ten recommendations. **NDCG@10** also accounts for position, so finding a relevant item at rank 1 counts more than finding it at rank 10. The @20 columns extend the list to twenty items.

Each cell shows the relative change in the mean score compared with our reproduction of BM3. The largest difference was in Clothing, where the gate raised NDCG@10 from 0.0224 to 0.0242.

| Dataset | Recall@10 | Recall@20 | NDCG@10 | NDCG@20 |
| --- | ---: | ---: | ---: | ---: |
| Clothing | +7.53% | +7.21% | +7.81% | +7.64% |
| Sports | +6.13% | +5.66% | +7.14% | +6.62% |
| Electronics | +5.11% | +4.79% | +5.18% | +5.04% |
| Baby | +0.21% | +0.61% | +0.46% | +0.64% |

The [score table](../results/bm3_results_long.csv) distinguishes the original paper, our reproduction (`restored`) and the extension (`adapter`). The percentages use unrounded means. The [configuration summary](../results/bm3_seed_aggregated_results.csv) contains ten seeds for each of three adapter configurations per dataset.

### From a run to a table

The [trainer](../src/common/trainer.py) selects an epoch using [validation Recall@20](../src/configs/overall.yaml). The [table builder](../analysis/bm3_make_summary_from_split_logs.py) reports the adapter configuration with the highest mean test Recall@10 per dataset and uses that configuration for the [statistical comparisons](../results/bm3_significance.csv).

## What the gate learns

The original model learns a graph of user–item interactions and aligns its representations with image and text features. In [our implementation](../src/models/bm3.py), `_compute_mm_item` projects both features into the same space. A linear layer reads them together and a softmax produces two weights that sum to one.

The gate answers **how much image versus text?** A separate parameter, `mm_weight`, controls how strongly the combined features contribute to the item representation alongside the graph and item ID. The weights depend on the item. The user representation personalizes the final ranking.

We also tested a second gate that learned the balance between the graph and the combined features. That version performed similarly to a fixed balance, so the [default configuration](../src/configs/model/BM3.yaml) uses a single learned gate.

## Compare two runs

1. Prepare a dedicated Python environment with NumPy, pandas, SciPy, PyYAML and a patched PyTorch build compatible with your platform. The [dependency list](../requirements.txt) records an earlier PyTorch pin (1.11.0). The original Linux experiments used Python 3.7.12, PyTorch 1.13.1+cu117 and CUDA 11.7 on an RTX 6000 Ada. See [PyTorch advisories](https://github.com/pytorch/pytorch/security/advisories) when selecting a build. Use trusted checkpoints.
2. Follow the [preprocessing guide](../data/README.md) to prepare the splits and aligned features. For Baby, place `baby.inter`, `image_feat.npy` and `text_feat.npy` inside `data/baby/`. The [dataset configurations](../src/configs/dataset) also cover `clothing`, `sports` and `elec`.
3. Start at the repository root. The first run disables the extra item features. The second enables them for the same seed.

```bash
cd src
python main.py --dataset baby --seed 999 --mm_weight 0
python main.py --dataset baby --seed 999 --mm_weight 1
```

Compare the Recall and NDCG results in the logs. For the full experiment, see the [configuration tables](../configs), [cluster scripts](../scripts) and [log analysis tools](../analysis). Adapt the input directories and scheduler paths to your environment.
