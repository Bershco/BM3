# BM3 · Learning when images matter more than text

A photo tells you what a running shoe looks like. The description tells you whether it has a waterproof lining. How should a recommender weigh those clues when it ranks products?

[BM3](https://arxiv.org/abs/2207.05969) learns from the products people interact with, along with product photos and descriptions. We extended it with a **gate that learns a different mix of image and text for every item**. That mix feeds directly into the recommendation score.

![A running shoe’s photo and description receive learned weights. The recommender combines them with interaction history to rank items.](images/learned-weights.png)

## Did it change the rankings?

In our experiments on four Amazon Reviews datasets, the largest gains came from Clothing. The share of relevant items appearing in the top ten recommendations (**Recall@10**) rose by **7.53%** relative to our reproduced BM3 baseline. The corresponding gains were **6.13%** for Sports, **5.11%** for Electronics and **0.21%** for Baby.

[Explore all four metrics](docs/experiments.md) · [Run a comparison](docs/experiments.md#compare-two-runs) · [See the gate in PyTorch](src/models/bm3.py)

## Credits

Project by Roee Hersco and Yonatan Baruch Baruch at Ben-Gurion University of the Negev. Built on [Zhou et al.'s BM3 implementation](https://github.com/enoche/BM3). See the [license](LICENSE).
