# LEGONAS

LEGONAS is a block-level search space and benchmark for small convolutional networks. A network
has a stem and four stages with fixed widths (32/64/128/256) and resolutions (56/28/14/7 for a
224×224 input). The stem gene chooses one of eight stems and each stage gene one of sixteen
published block families (ResNet, ResNeSt, Fused-MBConv, MBConv, RegNet, ConvNeXt, ConvNeXt V2,
FasterNet, RepViT, UniRepLKNet, MobileNetV4 UIB and MQA, Ghost bottleneck, ShuffleNetV2, MixNet
and PP-LCNetV2), which gives 8 × 16⁴ = 524,288 architectures.

**LEGONAS-Bench** contains 1,000 of these architectures, trained from scratch on CIFAR-10. 801 of
them are a uniform random sample of the space, and 199 were proposed by NSGA-II and Regularized
Evolution.

This repository accompanies the paper "LEGONAS: A Block-Level Search Space and Benchmark for
Placing Efficient Convolutional Blocks under Tight Parameter Budgets" by Emirhan Aydın and
Mahir Kaya (code release v1.2, LEGONAS-Bench 1.1).

## Contents

| Path | Content |
|---|---|
| `legonas_bench/` | LEGONAS-Bench: the 1,000 architectures and all retraining runs with per-epoch curves, costs, proxy scores, test results and test-access log (see its [README](legonas_bench/README.md)) |
| `nas/` | Search space, blocks and stems, model builder, cost measurement, data loading, training, search algorithms (NSGA-II, Regularized Evolution, random search and others), evaluation cache and recovery |
| `main.py` | Entry point for a search run |
| `scripts/analysis/additive_model.py` | Block map, additive model, position ablation and comparison with cheap signals, computed from the released tables only |
| `scripts/analysis/` | Zero-cost proxies, rank stability and random-baseline analyses |
| `scripts/train_fixed.py` | Training of a genome or baseline under a fixed protocol, with the logged test evaluation |
| `scripts/small_nets.py`, `scripts/cifar_resnet.py` | Baselines that torchvision and timm do not provide |
| `scripts/select_finalists.py` | The finalist rules R1–R5 |
| `scripts/bench_grow/` | Uniform sampling, training and proxy scoring of the benchmark architectures |
| `scripts/bench/` | Builder of LEGONAS-Bench from the raw experiment outputs |
| `configs/` | Search configurations (`cifar10_nsga2_fullscale.yaml`, `cifar10_evolution_fullscale.yaml`, `v11/cifar10_random_seed11.yaml`) |
| `configs/v11/`, `configs/bench_grow/` | Final, transfer, stronger-recipe and native-resolution protocols, and the selected finalists (`finalists.json`) |
| `tests/` | Unit tests |

## Installation

Python 3.10 or newer (the experiments used PyTorch 2.9.1, torchvision 0.24.1, timm 1.0.26 and
NumPy 2.3.5).

```bash
pip install -r requirements.txt
python -m pytest tests -q
```

## Usage

The main benchmark results of the paper can be recomputed on a CPU in a few seconds:

```bash
python scripts/analysis/additive_model.py --bench legonas_bench
```

A single architecture can be looked up instead of trained:

```python
from legonas_bench.legonas_bench import LegonasBench

bench = LegonasBench("legonas_bench")
bench.query("inception-unireplknet-convnextv2-mixnet-regnet")   # results and costs
bench.uniform()                                                 # the 801 uniformly drawn architectures
```

A search run (CIFAR-10, 45k/5k training–validation split; the test set is never loaded):

```bash
python main.py --config configs/cifar10_nsga2_fullscale.yaml --results experiments
```

Training a finalist or a baseline under the final protocol, with one test evaluation:

```bash
python scripts/train_fixed.py --base-config configs/bench_grow/cifar10_portable_base.yaml \
    --protocol-config configs/v11/final_protocol.yaml \
    --model genome:inception,unireplknet,convnextv2,mixnet,regnet \
    --seed 11 --output experiments/v11/R1_s11 --evaluate-test
```

Baselines are given as `timm:<name>`, `torchvision:<name>`, `cifar_resnet:<depth>` or
`small:<name>`. CIFAR-100 and Tiny-ImageNet use `configs/v11/cifar100_base.yaml` and
`configs/v11/tinyimagenet_base.yaml`; the stronger CIFAR-10 recipe uses
`configs/v11/final_protocol_strong.yaml`. The datasets are not included and must be placed in the
folders named in the configurations.

## License

Code: MIT. LEGONAS-Bench data: CC BY 4.0 (see `legonas_bench/LICENSE`).
