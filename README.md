# FedAPTA

Official PyTorch implementation for **FedAPTA: Federated Multi-task Learning for Heterogeneous Devices with Adaptive Layer-wise Pruning and Task-aware Aggregation**.

## Repository Structure

- `fedml_experiments/standalone/fedapta/main_fedapta.py`: Main standalone FL training entry point.
- `fedml_api/` & `fedml_core/`: Data preprocessing (MNIST, FashionMNIST, SVHN, CIFAR-10, EMNIST), model builders, adaptive layer-wise pruning, binary-mask parameter recovery, and local trainers.
- `SM/hdbsm.py`: Cosine similarity calculation on local model updates and HDBSCAN task clustering.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Place datasets under `../data/` relative to the working directory (`../data/MNIST`, `../data/FashionMNIST`, `../data/SVHN`, `../data/cifar10`, `../data/EMNIST`).

## Usage

### 1. Main Training

Run FedAPTA on CIFAR-10 (non-i.i.d. Dirichlet $\alpha=0.5$, ResNet18, cyclic device pruning budgets $\{0, 0.2, 0.4, 0.6, 0.8\}$):

```bash
python fedml_experiments/standalone/fedapta/main_fedapta.py \
  --model pre_r18 \
  --dataset cifar10 \
  --data_dir ../data/cifar10 \
  --partition_method hetero \
  --partition_alpha 0.5 \
  --client_num_in_total 10 \
  --client_num_per_round 10 \
  --comm_round 100 \
  --epochs 5 \
  --batch_size 512 \
  --lr 0.1 \
  --freeze_layer 1 \
  --pr 1 \
  --dc 1 \
  --pr_strategy loop \
  --seed 1111
```

- Supported backbones: `pre_r18` (ResNet18), `pre_sfnet` (ShuffleNetV2).
- Optional experiment tracking: add `--use_wandb` or `--use_swanlab`.
- Snapshot export for clustering: add `--sm True` to export client models under `./models_loop/`.

### 2. Task Clustering (`SM/`)

After exporting 5-task client snapshots, run cosine similarity calculation and HDBSCAN clustering:

```bash
cd SM
python hdbsm.py --tag rec_pre_r18_hetero
```

## Citation

```bibtex
@article{yu2025fedapta,
  title={FedAPTA: Federated Multi-task Learning for Heterogeneous Devices with Adaptive Layer-wise Pruning and Task-aware Aggregation},
  author={Yu, Zhen and Yuan, Yachao and Wang, Jin and Cheng, Zhipeng and Hu, Jianhua},
  journal={arXiv preprint arXiv:2508.02230},
  year={2025}
}
```

## Acknowledgements

This project uses or references code from the following open-source projects:

- [FedML](https://github.com/FedML-AI/FedML/)
- [PFLlib](https://github.com/TsingZ0/PFLlib)
- [FedDC](https://github.com/gaoliang13/FedDC)
- [FedLPS](https://github.com/YongzheJia/FedLPS/)
- [FedRolex](https://github.com/AIoT-MLSys-Lab/FedRolex/)

We thank the authors for their great work.
