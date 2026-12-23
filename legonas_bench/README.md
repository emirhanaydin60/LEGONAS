# LEGONAS-Bench 1.1

LEGONAS-Bench is a benchmark of 1,000 heterogeneous convolutional architectures, each trained
from scratch with early stopping on CIFAR-10 and stored with its per-epoch training curve, its
costs (parameters, FLOPs, per-stage breakdown, training time) and five zero-cost proxy scores. The
architectures come from LEGONAS, a macro search space in which each of four stages chooses one of
sixteen efficient block families and the stem one of eight stems (524,288 architectures).

801 of the architectures were drawn uniformly at random, so statements about the whole space can be
made from them without selection bias. The other 199 were proposed by NSGA-II and Regularized
Evolution. The two parts should be kept separate in an analysis. The benchmark is meant for work on
block placement, performance predictors, zero-cost proxies, learning-curve methods and search
algorithms in a space where the block type changes from stage to stage.

The release also contains every retraining run reported in the paper (finalists and published
networks on CIFAR-10, CIFAR-100 and Tiny-ImageNet, stronger recipes, single-family networks and
architectures proposed by the additive model), with per-epoch curves, validation and test results,
protocol hashes and test-set accesses.

## Contents

| File | Rows | Content |
|---|---:|---|
| `data/candidates.csv` | 1,000 | One row per architecture: genome, origin, final validation metrics (accuracy, Macro-F1, loss), parameters, FLOPs, per-stage parameters and FLOPs, best and total epochs, training time, peak GPU memory, GPU type. |
| `data/candidate_curves.csv` | 21,735 | Per-epoch learning rate, training loss and Macro-F1, validation loss and Macro-F1 of every architecture. |
| `data/proxies.csv` | 3,000 | GradNorm, SNIP, SynFlow, NASWOT and ZiCo for every architecture with three initialization seeds each, and the number of convolutional and linear layers. |
| `data/hardware_pairs.csv` | 17 | Validation accuracy of architectures that were trained on both GPU types. |
| `data/retrained_runs.csv` | 122 | Retraining runs: validation and, where evaluated, test metrics, costs, latency, GPU type and protocol hash. |
| `data/retrained_curves.csv` | 6,822 | Per-epoch curves of these runs. |
| `data/test_access_log.jsonl` | 106 | Test-set accesses of the runs in this release (model, output, protocol hash, seed, time). One retest of the unchanged Tiny-ImageNet R1 checkpoint is marked with `"purpose": "prediction_export"`. |
| `search_space.json` | | Stems, blocks, stage widths, input size and genome format. |
| `protocols/` | | Final, transfer, stronger-recipe and native-resolution protocols and the finalist genomes. |
| `legonas_bench.py` | | Small pandas loader. |
| `SHA256SUMS` | | Checksums of all files. |

A genome is written `stem-stage1-stage2-stage3-stage4`, for example
`inception-unireplknet-convnextv2-mixnet-regnet` (finalist R1).

### Origin of the architectures

| `algorithm` | `random_initial_sample` | Rows | Uniform sample |
|---|---|---:|---|
| `uniform` | False | 673 | yes |
| `random_search` | False | 112 | yes |
| `nsga2`, `evolution` | True | 16 | yes |
| `nsga2`, `evolution` | False | 199 | no |

`parameters` counts the training-time network, in which re-parameterizable convolutions have several
branches. `inference_parameters` counts the merged network and is the value used in the paper.
GPU latency was measured only for the 215 architectures evaluated by the two searches.

### Groups in `retrained_runs.csv`

| `campaign` / `group` | Content |
|---|---|
| `v11` / `finalists_final`, `baselines_final`, `cifar_resnets_final` | CIFAR-10, final protocol (CIFAR ResNets here at 224×224) |
| `v11` / `homogeneous_search` | 16 networks with one block family in all stages, search protocol, validation only |
| `v11` / `cifar100_*`, `tinyimagenet_*` | Transfer runs |
| `v11_strong` | Stronger Tiny-ImageNet recipe |
| `followup_1` / `exp_strong` | Stronger CIFAR-10 recipe |
| `followup_1` / `exp_homog`, `exp_native32`, `exp_small` | Single-family networks, CIFAR ResNets at 32×32 and small published networks, final protocol |
| `followup_1` / `exp_anchor` | One repeated run on the second GPU type, validation only |
| `followup_2` / `extra_seeds`, `small_networks` | Further seeds and the published networks below 270k parameters, final protocol |
| `followup_2` / `model_proposals` | Architectures proposed by the additive model, search protocol, validation only |

One further baseline, MobileNetV4-Conv-S-0.35, was trained and tested but is not part of the
comparison or of these tables. It did not train properly under the common protocol (46.78% test
accuracy); the supplementary material of the paper gives the details.

## Usage

```python
from legonas_bench import LegonasBench

bench = LegonasBench("legonas_bench")
bench.uniform()                                                 # the 801 uniformly drawn architectures
bench.query("inception-unireplknet-convnextv2-mixnet-regnet")   # final results and costs
bench.curve("inception-unireplknet-convnextv2-mixnet-regnet")   # per-epoch curve
bench.at_epoch(8)                                               # every architecture after 8 epochs
bench.proxy_scores()                                            # seed-averaged proxy scores
```

## How the data were produced

Search protocol (all 1,000 architectures, the 16 homogeneous networks and the model proposals):
CIFAR-10 training partition split 45,000 / 5,000 (stratified, split seed 42), images upsampled to
224×224, horizontal flipping only, AdamW (learning rate 1e-3, weight decay 1e-4), batch size 32, at
most 100 epochs, ReduceLROnPlateau on validation loss (factor 0.5, patience 4), early stopping on
validation loss (patience 8, minimum improvement 1e-3), checkpoint with the lowest validation loss,
training seed 11, deterministic kernels. The CIFAR-10 test partition was never used for these
architectures. FLOPs follow the convention of the paper (one multiply–accumulate = 2 FLOPs).

The searches and most of the random search ran on an NVIDIA RTX 3060, the other architectures on
RTX 5060 Ti cards (column `gpu`). Architectures trained on both types show no systematic
difference, but single differences of up to 1.8 percentage points.

Proxies: one fixed training batch of 64 images, initialization seeds 0, 1 and 2, no training. NASWOT
uses sign-of-input codes for non-ReLU activations; ZiCo is the score of the authors' reference
implementation.

## Limitations

Each architecture was trained once with one seed. The standard deviation of a single run is about
0.7 percentage points, so differences of about one point between two architectures are within the
noise. Only CIFAR-10 at an upsampled resolution is covered, with one block per stage and fixed
widths. The blocks are compact adaptations to a common stage contract and not faithful
re-implementations of the original networks.

## License and citation

Data: CC BY 4.0. Code (`legonas_bench.py`, build scripts): MIT. See `LICENSE`.
Please cite the LEGONAS paper (see `CITATION.cff`).

## Reproducing this folder

The folder is generated from the raw experiment outputs with
`python scripts/bench/build_legonas_bench.py --out legonas_bench` in the LEGONAS repository. The raw
outputs (checkpoints and logs) are not included.
