import argparse
import copy
import os
import time

import hdbscan
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torchvision
from torch.nn import Module


def create_r18(output_dim):
    model = torchvision.models.resnet18(pretrained=True)
    model.fc = nn.Linear(512, output_dim)

    # Change BN to GN todo
    model.bn1 = nn.GroupNorm(num_groups=2, num_channels=64)

    model.layer1[0].bn1 = nn.GroupNorm(num_groups=2, num_channels=64)
    model.layer1[0].bn2 = nn.GroupNorm(num_groups=2, num_channels=64)
    model.layer1[1].bn1 = nn.GroupNorm(num_groups=2, num_channels=64)
    model.layer1[1].bn2 = nn.GroupNorm(num_groups=2, num_channels=64)

    model.layer2[0].bn1 = nn.GroupNorm(num_groups=2, num_channels=128)
    model.layer2[0].bn2 = nn.GroupNorm(num_groups=2, num_channels=128)
    model.layer2[0].downsample[1] = nn.GroupNorm(num_groups=2, num_channels=128)
    model.layer2[1].bn1 = nn.GroupNorm(num_groups=2, num_channels=128)
    model.layer2[1].bn2 = nn.GroupNorm(num_groups=2, num_channels=128)

    model.layer3[0].bn1 = nn.GroupNorm(num_groups=2, num_channels=256)
    model.layer3[0].bn2 = nn.GroupNorm(num_groups=2, num_channels=256)
    model.layer3[0].downsample[1] = nn.GroupNorm(num_groups=2, num_channels=256)
    model.layer3[1].bn1 = nn.GroupNorm(num_groups=2, num_channels=256)
    model.layer3[1].bn2 = nn.GroupNorm(num_groups=2, num_channels=256)

    model.layer4[0].bn1 = nn.GroupNorm(num_groups=2, num_channels=512)
    model.layer4[0].bn2 = nn.GroupNorm(num_groups=2, num_channels=512)
    model.layer4[0].downsample[1] = nn.GroupNorm(num_groups=2, num_channels=512)
    model.layer4[1].bn1 = nn.GroupNorm(num_groups=2, num_channels=512)
    model.layer4[1].bn2 = nn.GroupNorm(num_groups=2, num_channels=512)

    assert len(dict(model.named_parameters()).keys()) == len(
        model.state_dict().keys()), 'More BN layers are there...'
    return model


def create_sfnet(output_dim):
    model = torchvision.models.shufflenet_v2_x1_0(pretrained=True)
    model.fc = nn.Linear(1024, output_dim)

    # Replace BN layers with GroupNorm
    model.conv1[1] = nn.GroupNorm(num_groups=2, num_channels=24)

    model.stage2[0].branch1[1] = nn.GroupNorm(2, 24)
    model.stage2[0].branch1[3] = nn.GroupNorm(2, 58)
    model.stage2[0].branch2[1] = nn.GroupNorm(2, 58)
    model.stage2[0].branch2[4] = nn.GroupNorm(2, 58)
    model.stage2[0].branch2[6] = nn.GroupNorm(2, 58)
    for i in [1, 2, 3]:
        model.stage2[i].branch2[1] = nn.GroupNorm(2, 58)
        model.stage2[i].branch2[4] = nn.GroupNorm(2, 58)
        model.stage2[i].branch2[6] = nn.GroupNorm(2, 58)

    model.stage3[0].branch1[1] = nn.GroupNorm(2, 116)
    model.stage3[0].branch1[3] = nn.GroupNorm(2, 116)
    model.stage3[0].branch2[1] = nn.GroupNorm(2, 116)
    model.stage3[0].branch2[4] = nn.GroupNorm(2, 116)
    model.stage3[0].branch2[6] = nn.GroupNorm(2, 116)
    for i in range(1, 8):
        model.stage3[i].branch2[1] = nn.GroupNorm(2, 116)
        model.stage3[i].branch2[4] = nn.GroupNorm(2, 116)
        model.stage3[i].branch2[6] = nn.GroupNorm(2, 116)

    model.stage4[0].branch1[1] = nn.GroupNorm(2, 232)
    model.stage4[0].branch1[3] = nn.GroupNorm(2, 232)
    model.stage4[0].branch2[1] = nn.GroupNorm(2, 232)
    model.stage4[0].branch2[4] = nn.GroupNorm(2, 232)
    model.stage4[0].branch2[6] = nn.GroupNorm(2, 232)
    for i in [1, 2, 3]:
        model.stage4[i].branch2[1] = nn.GroupNorm(2, 232)
        model.stage4[i].branch2[4] = nn.GroupNorm(2, 232)
        model.stage4[i].branch2[6] = nn.GroupNorm(2, 232)

    model.conv5[1] = nn.GroupNorm(2, 1024)

    assert not any(isinstance(m, nn.BatchNorm2d) for m in model.modules()), "Unreplaced BatchNorm2d layers remain."
    return model


def cluster_pytorch_models_by_weighted_cosine_v2(model_list, tag='tag', n_layers=None, use_avg=True, diff=True):
    """Cluster PyTorch models using cosine similarity on the last n_layers parameters and HDBSCAN."""
    assert all(isinstance(m, Module) for m in model_list), "Input must be a list of PyTorch Module instances."

    # Extract and flatten parameters from the last n_layers
    model_vectors = []

    if diff:
        if 'sfnet' in tag:
            init_model = [create_sfnet(cls) for cls in [10, 10, 10, 10, 62]]
        elif 'r18' in tag:
            init_model = [create_r18(cls) for cls in [10, 10, 10, 10, 62]]
    for i, model in enumerate(model_list):
        vec = []
        params = list(model.parameters())

        if n_layers is not None and n_layers > 0:
            if n_layers > len(params):
                n_layers = len(params)
            params = params[-n_layers:]

        if diff:
            ds_i = i // 10
            base_model = init_model[ds_i]
            base_params = list(base_model.parameters())
            base_params = base_params[-len(params):]
            params = [param - base_param for param, base_param in zip(params, base_params)]

        for param in params:
            vec.append(param.detach().cpu().numpy().ravel())

        if vec:
            model_vectors.append(copy.deepcopy(np.concatenate(vec)))
        else:
            model_vectors.append(np.array([]))

    # Compute pairwise cosine similarity matrix
    num_models = len(model_vectors)
    sim_matrix = np.zeros((num_models, num_models))

    for i in range(num_models):
        vec_i = model_vectors[i]
        for j in range(i, num_models):
            vec_j = model_vectors[j]

            if len(vec_i) == len(vec_j):
                vec_i = torch.tensor(vec_i)
                vec_j = torch.tensor(vec_j)
                cos_sim = torch.nn.functional.cosine_similarity(vec_i.unsqueeze(0), vec_j.unsqueeze(0))
                sim = cos_sim.item()

            # Use sliding-window cosine similarity when parameter lengths differ
            else:
                if len(vec_i) > len(vec_j):
                    longer_vec = vec_i
                    shorter_vec = vec_j
                else:
                    longer_vec = vec_j
                    shorter_vec = vec_i

                similarities = []
                for start in range(len(longer_vec) - len(shorter_vec) + 1):
                    window = torch.tensor(longer_vec[start:start + len(shorter_vec)])
                    shorter_tensor = torch.tensor(shorter_vec)
                    local_sim = torch.nn.functional.cosine_similarity(window.unsqueeze(0), shorter_tensor.unsqueeze(0))
                    similarities.append(local_sim.item())
                    break

                if use_avg:
                    sim = np.mean(similarities)
                else:
                    sim = np.max(similarities)

            sim_matrix[i, j] = sim
            sim_matrix[j, i] = sim

    path = f'cos_loop_{tag}_{n_layers}'
    if not os.path.exists(path):
        os.makedirs(path)
    # Save similarity matrix heatmap
    try:
        plt.figure(figsize=(100, 80))
        sns.heatmap(sim_matrix, annot=True, fmt='g', cmap='Blues',
                    xticklabels=np.arange(50),
                    yticklabels=np.arange(50))
        method = "Avg" if use_avg else "Max"
        plt.title(f'Model Similarity Matrix on {tag} (Sliding Window {method})')
        plt.xlabel('Client Indexs')
        plt.ylabel('Client Indexs')
        plt.savefig(f'{path}//ModelSimilarity_SlidingWindow_{method}.png')
        plt.close()
        plt.close('all')
    except:
        pass

    # Compute distance matrix and run HDBSCAN
    dist_matrix = 1.0 - sim_matrix
    clusterer = hdbscan.HDBSCAN(metric='precomputed', min_cluster_size=5, min_samples=1)
    labels = clusterer.fit_predict(dist_matrix)

    clusters = {}
    for idx, label in enumerate(labels):
        if label == -1:
            continue  # Ignore noise points
        clusters.setdefault(label, []).append(idx)

    clustered_model_indices = list(clusters.values())

    # Save clustering outputs
    method = "avg" if use_avg else "max"
    file_name1 = f"{path}//sim_matrix_sliding_window_{method}"
    file_name2 = f"{path}//dist_matrix_sliding_window_{method}"
    file_name3 = f"{path}//clustered_sliding_window_{method}"

    np.save(file_name1, sim_matrix)
    np.save(file_name2, dist_matrix)

    with open(file_name1 + '.txt', 'w') as f:
        f.write(str(sim_matrix))
    with open(file_name2 + '.txt', 'w') as f:
        f.write(str(dist_matrix))
    with open(file_name3 + '.txt', 'w') as f:
        for i, cluster in enumerate(clustered_model_indices):
            f.write(f"Cluster {i + 1} (size {len(cluster)}): {cluster}" + '\n')

    return clustered_model_indices


def load_resume(ckp_path):
    if os.path.isfile(ckp_path):
        print("=> loading checkpoint '{}'".format(ckp_path))
        checkpoint = torch.load(ckp_path)
        # Try to load the whole model.
        try:
            model = checkpoint['model']
            if isinstance(model, torch.nn.DataParallel):
                model = model.module
        except (KeyError, TypeError):
            print('\'model\' of the checkpoint not found.')
            # The whole model is not saved, try to load weights.
            try:
                model.load_state_dict(checkpoint['state_dict'])
            except (KeyError, TypeError, RuntimeError, UnboundLocalError):
                # Model saved as 'torch.save(model, path)'.
                print('\'state_dict\' of the checkpoint not found.')
                model = torch.load(ckp_path)

        print("=> loaded checkpoint '{}'"
              .format(ckp_path))
        return model
    else:
        print("=> no checkpoint found at '{}'".format(ckp_path))
        return None


def add_args(parser):
    """
    parser : argparse.ArgumentParser
    return a parser added with args required by fit
    """
    # Training settings

    parser.add_argument('--tag', type=str, default='tag')
    parser.add_argument('--n_layers', type=int, default=2)

    return parser


start_time = time.perf_counter()

parser = add_args(argparse.ArgumentParser())
args = parser.parse_args()

# args.tag format: {pr|rec}_{pre_r18|pre_sfnet}_{hetero|homo}
model_list = []
ds_name = ['mn', 'fmn', 'svhn', 'cf10', 'emn']
for ds in ds_name:
    for i in range(10):
        path = f'..//models_loop//{args.tag}_{ds}//{i}.pth.tar'
        print(path)
        model = load_resume(path)
        model_list.append(model)

print([type(_) for _ in model_list])

clustered = cluster_pytorch_models_by_weighted_cosine_v2(model_list, tag=args.tag, n_layers=args.n_layers, diff=True)
print(clustered)
print(f"Identified {len(clustered)} clusters:")
for i, cluster in enumerate(clustered):
    print(f"Cluster {i + 1} (size {len(cluster)}): {cluster}")

end_time = time.perf_counter()
elapsed_time = end_time - start_time

hours = int(elapsed_time // 3600)
minutes = int((elapsed_time % 3600) // 60)
seconds = int(elapsed_time % 60)
print(f"Elapsed time: {hours}h {minutes}m {seconds}s")
