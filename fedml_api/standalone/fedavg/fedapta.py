import copy
import logging

logging.getLogger('PIL').setLevel(logging.WARNING)
logging.getLogger('matplotlib').setLevel(logging.WARNING)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.prune as torch_prune
try:
    import wandb
except ImportError:
    wandb = None
from fedml_api.standalone.fedavg.client import Client
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay

import matplotlib.pyplot as plt
import seaborn as sns
import os
import matplotlib.dates as mdates

from scipy.optimize import minimize, Bounds, NonlinearConstraint

import random
from collections import OrderedDict

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['pdf.fonttype'] = 42
torch.set_printoptions(precision=6, sci_mode=False)


class FedAPTA(object):
    def __init__(self, dataset, device, args, model_trainer):
        self.device = device
        self.args = args
        [train_data_num, test_data_num, train_data_global, test_data_global,
         train_data_local_num_dict, train_data_local_dict, test_data_local_dict, class_num] = dataset
        self.train_global = train_data_global
        self.test_global = test_data_global
        self.val_global = None
        self.train_data_num_in_total = train_data_num
        self.test_data_num_in_total = test_data_num

        self.client_list = []
        self.train_data_local_num_dict = train_data_local_num_dict
        self.train_data_local_dict = train_data_local_dict
        self.test_data_local_dict = test_data_local_dict

        self.model_trainer = model_trainer
        self._setup_clients(train_data_local_num_dict, train_data_local_dict, test_data_local_dict, model_trainer)
        self.prune_strategy = args.pr_strategy

    def _setup_clients(self, train_data_local_num_dict, train_data_local_dict, test_data_local_dict, model_trainer):
        logging.info("############setup_clients (START)#############")
        for client_idx in range(self.args.client_num_per_round):
            c = Client(client_idx, train_data_local_dict[client_idx], test_data_local_dict[client_idx],
                       train_data_local_num_dict[client_idx], self.args, self.device, model_trainer)
            self.client_list.append(c)
        logging.info("############setup_clients (END)#############")

    def recover(self, model_state, init_state):
        """Merge pruned weights by restoring masked-out positions (mask == 0) from init_state."""
        merged_state = {}
        for key in init_state:
            orig_key = f"{key}_orig"
            mask_key = f"{key}_mask"

            if orig_key in model_state and mask_key in model_state:
                orig_weight = model_state[orig_key].clone().detach().cuda()
                mask = model_state[mask_key].cuda()
                init_weight = init_state[key].cuda()

                # Restore pruned positions with initial weights
                orig_weight[mask == 0] = init_weight[mask == 0]

                merged_state[key] = orig_weight
            else:
                merged_state[key] = model_state[key].clone().detach().cuda()

        return merged_state

    def get_params(self, model_list, n_par=None):
        if n_par == None:
            exp_mdl = model_list[0]
            n_par = 0
            for name, param in exp_mdl.named_parameters():
                n_par += len(param.data.reshape(-1))

        param_mat = np.zeros((len(model_list), n_par)).astype('float32')
        for i, mdl in enumerate(model_list):
            idx = 0
            for name, param in mdl.named_parameters():
                temp = param.data.cpu().numpy().reshape(-1)
                param_mat[i, idx:idx + len(temp)] = temp
                idx += len(temp)
        return np.copy(param_mat)

    def set_model_from_params(self, mdl, params):
        dict_param = dict(mdl.named_parameters())
        idx = 0
        for name, param in mdl.named_parameters():
            weights = param.data
            length = len(weights.reshape(-1))
            dict_param[name].data.copy_(torch.tensor(params[idx:idx + length].reshape(weights.shape)).cuda())
            idx += length

        mdl.load_state_dict(dict_param)
        return mdl

    def train(self):
        print("=======================Clients=======================")
        if self.args.pr_strategy == 'loop':
            pruning_rates = [0, 0.2, 0.4, 0.6, 0.8, 0, 0.2, 0.4, 0.6, 0.8]
        elif self.args.pr_strategy in ['0', '0.2', '0.4', '0.6', '0.8']:
            pruning_rates = [float(self.args.pr_strategy)] * 10
        else:
            pruning_rates = [0.0] * self.args.client_num_in_total
        print('Pruning rates of clients:', pruning_rates)
        logging.info("=================FedAPTA training on %s=================" % self.args.dataset)
        w_global = copy.deepcopy(self.model_trainer.get_model_params())
        init_model = copy.deepcopy(self.model_trainer.get_model())
        # new
        n_list = []
        for idx, client in enumerate(self.client_list):
            n_list.append(client.get_sample_number())

        n_data_per_client = sum(n_list) / len(n_list)
        n_iter_per_epoch = np.ceil(n_data_per_client / self.args.batch_size)
        n_minibatch = (self.args.epochs * n_iter_per_epoch).astype(np.int64)

        weight_list = np.asarray(n_list)
        weight_list = weight_list / np.sum(weight_list) * self.args.client_num_in_total

        n_par = len(self.get_params([init_model])[0])
        parameter_drifts = np.zeros((self.args.client_num_in_total, n_par)).astype('float32')
        init_par_list = self.get_params([init_model], n_par)[0]
        clnt_params_list = np.ones(self.args.client_num_in_total).astype('float32').reshape(-1,
                                                                                            1) * init_par_list.reshape(
            1, -1)  # n_clnt X n_par
        state_gadient_diffs = np.zeros((self.args.client_num_in_total + 1, n_par)).astype(
            'float32')  # including cloud state

        cur_glb_model = copy.deepcopy(init_model)
        cur_glb_model.load_state_dict(copy.deepcopy(w_global))
        glb_mdl_param = self.get_params([cur_glb_model], n_par)[0]

        # freeze layers.
        if self.args.model in ["pre_r18", "pre_resnet18", "r18", "resnet18"]:
            init_model = self._freeze_layers_r18(self.args.freeze_layer, init_model)
        elif self.args.model in ["pre_ShuffleNet", "pre_shufflenet", "pre_sfnet", "ShuffleNet", "shufflenet", "sfnet"]:
            init_model = self._freeze_layers_sfnet(self.args.freeze_layer, init_model)

        best_acc = 0.0
        prefix = '_'.join(['pr' + str(self.args.pr) + 'dc' + str(self.args.dc), self.args.model,
                           self.args.partition_method, self.args.dataset, '_'])
        suffix = self.args.suffix
        filename = prefix + str(suffix)

        for round_idx in range(self.args.comm_round):
            logging.info("################Communication round : {}".format(round_idx))

            """
            for scalability: following the original FedAvg algorithm, we uniformly sample a fraction of clients in each round.
            Instead of changing the 'Client' instances, our implementation keeps the 'Client' instances and then updates their local dataset 
            """
            if self.args.update_client or round_idx == 0:
                client_indexes = self._client_sampling(round_idx, self.args.client_num_in_total,
                                                       self.args.client_num_per_round)
            logging.info("client_indexes = " + str(client_indexes))

            # Adjusting lr.
            if self.args.lr_schedule and round_idx in self.args.milestones:
                self.args.lr = self.args.lr * self.args.lr_gama

            global_mdl = torch.tensor(glb_mdl_param, dtype=torch.float32).cuda()  # Theta
            delta_g_sum = np.zeros(n_par)

            for idx, client in enumerate(self.client_list):
                # update dataset
                client_idx = client_indexes[idx]
                client.update_local_dataset(client_idx, self.train_data_local_dict[client_idx],
                                            self.test_data_local_dict[client_idx],
                                            self.train_data_local_num_dict[client_idx])

                # ---------------------------------pruning and training------------------------------------------
                local_model = copy.deepcopy(init_model)
                local_model.load_state_dict(copy.deepcopy(w_global))

                if self.args.pr:
                    layers_pr_dict = self.new_calculate_layerwise_pruning_rates(local_model, pruning_rates[idx])
                    self.validate_pruning_amount(local_model, layers_pr_dict, pruning_rates[idx])
                    final_pr = list(layers_pr_dict.values())
                    pr_model = self.prune_model_layerwise(local_model, final_pr)

                    for k, v in layers_pr_dict.items():
                        print(f"Layer:{k} ---- pruning rate: {v}")

                    print("L1 pruning on client %s finished" % str(client_idx))
                else:
                    pr_model = local_model

                # Local training.
                if self.args.dataset in ["cifar10", "cf10"]:
                    alpha = 0.01
                else:  # "mnist", "mn", "fashionmnist", "FashionMNIST", "fmn", "fmnist", "svhn", "SVHN", "sn"
                    alpha = 0.1
                local_update_last = state_gadient_diffs[idx]  # delta theta_i
                global_update_last = state_gadient_diffs[-1] / weight_list[idx]  # delta theta
                alpha = alpha / weight_list[idx]
                hist_i = torch.tensor(parameter_drifts[idx], dtype=torch.float32).cuda()  # h_i

                self.model_trainer.set_model(pr_model)
                w = client.train(copy.deepcopy(pr_model.state_dict()), round_idx, alpha, local_update_last,
                                 global_update_last, global_mdl, hist_i)

                # local recovery
                recovered_w = self.recover(w, w_global)
                recovered_mdl = copy.deepcopy(init_model)
                recovered_mdl.load_state_dict(recovered_w)

                if self.args.sm:
                    # rec
                    path1 = f'.//models//rec_{self.args.model}_{self.args.partition_method}_{self.args.dataset}'
                    if self.args.pr_strategy == 'loop':
                        path1 = f'.//models_loop//rec_{self.args.model}_{self.args.partition_method}_{self.args.dataset}'
                    if not os.path.exists(path1):
                        os.makedirs(path1)
                    filename1 = f'{path1}//{idx}.pth.tar'
                    state1 = {
                        'round': round_idx + 1,
                        'best_acc': best_acc,
                        'model': recovered_mdl,
                    }
                    torch.save(state1, filename1)
                    logging.info("Checkpoint is saved at %s" % filename1)

                    # pr
                    pr_model.load_state_dict(w)
                    path2 = f'.//models//pr_{self.args.model}_{self.args.partition_method}_{self.args.dataset}'
                    if self.args.pr_strategy == 'loop':
                        path2 = f'.//models_loop//pr_{self.args.model}_{self.args.partition_method}_{self.args.dataset}'
                    if not os.path.exists(path2):
                        os.makedirs(path2)
                    filename2 = f'{path2}//{idx}.pth.tar'
                    state2 = {
                        'round': round_idx + 1,
                        'best_acc': best_acc,
                        'model': pr_model,
                    }
                    torch.save(state2, filename2)
                    logging.info("Checkpoint is saved at %s" % filename2)

                # update
                curr_model_par = self.get_params([recovered_mdl], n_par)[0]
                delta_param_curr = curr_model_par - glb_mdl_param
                parameter_drifts[idx] += delta_param_curr
                beta = 1 / n_minibatch / self.args.lr

                state_g = local_update_last - global_update_last + beta * (-delta_param_curr)
                delta_g_cur = (state_g - state_gadient_diffs[idx]) * weight_list[idx]
                delta_g_sum += delta_g_cur
                state_gadient_diffs[idx] = state_g
                clnt_params_list[idx] = curr_model_par

            if self.args.sm:
                raise Exception("Okay")
            avg_mdl_param_sel = np.average(clnt_params_list[client_indexes], axis=0,
                                           weights=weight_list[client_indexes])

            delta_g_cur = 1 / self.args.client_num_in_total * delta_g_sum
            state_gadient_diffs[-1] += delta_g_cur

            # ag
            glb_mdl_param = avg_mdl_param_sel + np.mean(parameter_drifts, axis=0) if self.args.dc else avg_mdl_param_sel
            cur_glb_model = self.set_model_from_params(copy.deepcopy(init_model).cuda(), glb_mdl_param)
            w_global = copy.deepcopy(cur_glb_model.state_dict())

            # ------------------------------------ Test results ----------------------------------------
            if round_idx == self.args.comm_round - 1:
                best_acc = self._local_test_on_all_clients(round_idx, w_global, best_acc, init_model, filename)

            # per {frequency_of_the_test} round
            elif round_idx % self.args.frequency_of_the_test == 0:
                best_acc = self._local_test_on_all_clients(round_idx, w_global, best_acc, init_model, filename)

    def _client_sampling(self, round_idx, client_num_in_total, client_num_per_round):
        if client_num_in_total == client_num_per_round:
            client_indexes = [client_index for client_index in range(client_num_in_total)]
        else:
            num_clients = min(client_num_per_round, client_num_in_total)
            np.random.seed(round_idx)  # make sure for each comparison, we are selecting the same clients each round
            client_indexes = np.random.choice(range(client_num_in_total), num_clients, replace=False)
        logging.info("client_indexes = %s" % str(client_indexes))
        return client_indexes

    def _freeze_layers_r18(self, layer_num, model):
        if layer_num == 0:
            return model
        if layer_num == 1:
            for name, child in model.named_children():
                if "layer2" not in name:
                    for param in child.parameters():
                        param.requires_grad = False
                else:
                    break
        if layer_num == 2:
            for name, child in model.named_children():
                if "layer3" not in name:
                    for param in child.parameters():
                        param.requires_grad = False
                else:
                    break
        if layer_num == 3:
            for name, child in model.named_children():
                if "layer4" not in name:
                    for param in child.parameters():
                        param.requires_grad = False
                else:
                    break
        if layer_num == 4:
            for name, child in model.named_children():
                if "avgpool" not in name:
                    for param in child.parameters():
                        param.requires_grad = False
                else:
                    break
        return model

    def _freeze_layers_sfnet(self, layer_num, model):
        if layer_num == 0:
            return model
        # frozen layer_num: {0, 1, 2, 3, 4}
        # corresponding stages: {0, 2, 3, 4, conv5.0} (not break InvertedResidual block)
        frozen_modules = [0, 55, 149, 199, 203]  # index: layer_num; value: frozen modules until this layer_num.
        for idx, m in enumerate(model.named_modules()):
            if idx <= 1:  # 0 -- shufflenet, 1 -- conv1(this is a nn.Sequential, not a conv layer)
                continue
            if idx <= frozen_modules[layer_num]:
                if isinstance(m[1], (nn.Conv2d, nn.BatchNorm2d, nn.Linear)):
                    m[1].requires_grad_(False)
        return model

    def solve_pi(self, N_list, goal_list, p):
        N = np.array(N_list)
        goal = np.array(goal_list)

        # Sort layers by importance in descending order
        sort_idx = np.argsort(-goal)
        unsort_idx = np.argsort(sort_idx)
        N_sorted = N[sort_idx]
        n_var = len(N_sorted)

        def objective_function(x):
            return 0.0

        # Equality constraint: N * x = p * sum(N)
        def equality_constraint(x):
            return np.dot(N_sorted, x) - p * np.sum(N_sorted)

        # Monotonicity constraint: diff(x) >= 0
        def monotonicity_constraint(x):
            return np.diff(x)

        x0 = 0.5 * np.ones(n_var)
        bounds = Bounds(0, 1)
        eq_con = NonlinearConstraint(equality_constraint, 0, 0)
        ineq_con = NonlinearConstraint(monotonicity_constraint, 0, np.inf)

        result = minimize(
            fun=objective_function,
            x0=x0,
            method='trust-constr',
            bounds=bounds,
            constraints=[eq_con, ineq_con],
            options={'disp': False}
        )

        # Restore original layer order
        pi_sorted = result.x
        pi_original_order = pi_sorted[unsort_idx]

        return pi_original_order.tolist()

    def new_calculate_layerwise_pruning_rates(self, model, PRi, lambda_param=1e-4):
        goal_list = []
        conv_layers = []

        # 1. Collect trainable Conv2d layers and compute average L1 importance
        for module in model.modules():
            if isinstance(module, nn.Conv2d) and module.weight.requires_grad:
                conv_layers.append(module)
                weight = module.weight.data.abs()
                goal = weight.sum().item() / weight.numel()
                goal_list.append(goal)

        # 2. Min-max normalize layer importance
        goal_arr = np.array(goal_list)
        goal_min, goal_max = goal_arr.min(), goal_arr.max()
        if goal_max - goal_min == 0:
            normalized_goal = np.ones_like(goal_arr)
        else:
            normalized_goal = (goal_arr - goal_min) / (goal_max - goal_min) + 1e-3

        layers_params = np.array([m.weight.data.numel() for m in conv_layers])
        if PRi == 0:
            final_pr = np.zeros_like(layers_params)
        else:
            final_pr = self.solve_pi(layers_params, normalized_goal, PRi)
        print(f'layers_params: {layers_params}\tfinal_pr: {final_pr}')
        layers_pr_dict = dict(zip(conv_layers, final_pr))
        return layers_pr_dict

    def prune_model_layerwise(self, model, final_pr):
        pruned_layer_idx = 0

        for module in model.modules():
            if isinstance(module, nn.Conv2d) and module.weight.requires_grad:
                pruning_rate = final_pr[pruned_layer_idx]

                if pruning_rate >= 0:
                    # Structured L1 output-channel pruning (dim=0)
                    torch_prune.ln_structured(
                        module,
                        name="weight",
                        amount=pruning_rate,
                        n=1,
                        dim=0
                    )
                else:
                    raise ValueError(f"Invalid pruning rate: {pruning_rate}")

                pruned_layer_idx += 1

        return model

    def _local_test_on_all_clients(self, round_idx, w_global, best_acc, init_model, filename):

        print("################local_test_on_all_clients : {}".format(round_idx))

        train_metrics = {
            'num_samples': [],
            'num_correct': [],
            'losses': []
        }

        ratios = []

        client = self.client_list[0]

        self.model_trainer.set_model(copy.deepcopy(init_model))
        self.model_trainer.set_model_params(copy.deepcopy(w_global))
        for client_idx in range(self.args.client_num_in_total):
            """
            Note: for datasets like "fed_CIFAR100" and "fed_shakespheare",
            the training client number is larger than the testing client number
            """
            if self.test_data_local_dict[client_idx] is None:
                continue
            client.update_local_dataset(0, self.train_data_local_dict[client_idx],
                                        self.test_data_local_dict[client_idx],
                                        self.train_data_local_num_dict[client_idx])

            # train data
            train_local_metrics = client.local_test(False)
            train_metrics['num_samples'].append(copy.deepcopy(train_local_metrics['num_samples']))
            train_metrics['num_correct'].append(copy.deepcopy(train_local_metrics['num_correct']))
            train_metrics['losses'].append(copy.deepcopy(train_local_metrics['losses']))

            if client_idx == 0:
                # test data
                test_local_metrics = client.local_test(True)
                test_metrics = copy.deepcopy(test_local_metrics)

        # test on training dataset
        train_acc = sum(train_metrics['num_correct']) / sum(train_metrics['num_samples'])
        train_loss = sum(train_metrics['losses']) / sum(train_metrics['num_samples'])

        # test on test dataset
        test_acc = test_metrics['num_correct'] / test_metrics['num_samples']
        test_loss = test_metrics['losses'] / test_metrics['num_samples']
        if test_acc > best_acc:
            best_acc = test_acc

            # save the ckpt.
            if self.args.store_ckpt:
                path = './checkpoints/%s.pth.tar' % filename
                model = self.model_trainer.get_model()
                model.load_state_dict(w_global)
                state = {
                    'round': round_idx + 1,
                    'best_acc': best_acc,
                    'model': model,
                }
                torch.save(state, path)
                logging.info("Checkpoint is saved at %s" % path)

            print(f'!!!!!!!!!!!!!!!!!!!!THE BEST RESULT UPDATE(STRAT)!!!!!!!!!!!!!!!!!!!!')
            stats = {'round': round_idx,
                     'dataset': self.args.dataset,
                     'LOSS': test_loss,
                     'ACC': test_acc,
                     'precision_micro': test_metrics['precision_micro'],
                     'precision_macro': test_metrics['precision_macro'],
                     'precision_weighted': test_metrics['precision_weighted'],
                     'recall_micro': test_metrics['recall_micro'],
                     'recall_macro': test_metrics['recall_macro'],
                     'recall_weighted': test_metrics['recall_weighted'],
                     'f1_micro': test_metrics['f1_micro'],
                     'f1_macro': test_metrics['f1_macro'],
                     'f1_weighted': test_metrics['f1_weighted'],
                     'auc_micro': test_metrics['auc_micro'],
                     'auc_macro': test_metrics['auc_macro'],
                     'auc_weighted': test_metrics['auc_weighted'],
                     'fnr_micro': test_metrics['fnr_micro'],
                     'fnr_macro': test_metrics['fnr_macro'],
                     'fnr_weighted': test_metrics['fnr_weighted'],
                     'fpr_micro': test_metrics['fpr_micro'],
                     'fpr_macro': test_metrics['fpr_macro'],
                     'fpr_weighted': test_metrics['fpr_weighted'],
                     'fnp_micro': test_metrics['fnp_micro'],
                     'fnp_macro': test_metrics['fnp_macro'],
                     'fnp_weighted': test_metrics['fnp_weighted'],
                     'ftp_micro': test_metrics['ftp_micro'],
                     'ftp_macro': test_metrics['ftp_macro'],
                     'ftp_weighted': test_metrics['ftp_weighted'],
                     'num_classes': test_metrics['num_classes'],
                     'fpr': test_metrics['fpr'],
                     'tpr': test_metrics['tpr'],
                     'roc_auc': test_metrics['roc_auc'],
                     'precision': test_metrics['precision'],
                     'recall': test_metrics['recall'],
                     'average_precision': test_metrics['average_precision'],
                     'confusion_matrix': test_metrics['confusion_matrix'],
                     }

            path = f'.//RESULTS//{filename}'
            txt_filename = f'{path}//metrics.txt'
            if not os.path.exists(path):
                os.makedirs(path)
            with open(txt_filename, 'w') as f:
                for key, value in stats.items():
                    f.write(f'{key}: {value}\n')
                f.write('\n')

            # Plot ROC curves
            fpr, tpr, roc_auc = test_metrics['fpr'], test_metrics['tpr'], test_metrics['roc_auc']
            plt.figure(figsize=(12, 8))
            plt.plot(fpr["micro"], tpr["micro"], label=f'Micro-average ROC curve (AUC = {roc_auc["micro"]:.2f})')
            plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title(f'Micro-average ROC Curve on {self.args.dataset}')
            plt.legend(loc="lower right")
            plt.savefig(f'{path}//ROC-Micro-average.png')
            plt.close()

            plt.figure(figsize=(12, 8))
            plt.plot(fpr["macro"], tpr["macro"], label=f'Macro-average ROC curve (AUC = {roc_auc["macro"]:.2f})')
            plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title(f'Macro-average ROC Curve on {self.args.dataset}')
            plt.legend(loc="lower right")
            plt.savefig(f'{path}//ROC-Macro-average.png')
            plt.close()

            plt.figure(figsize=(12, 8))
            plt.plot(fpr["weighted"], tpr["weighted"],
                     label=f'Weighted-average ROC curve (AUC = {roc_auc["weighted"]:.2f})')
            plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title(f'Weighted-average ROC Curve on {self.args.dataset}')
            plt.legend(loc="lower right")
            plt.savefig(f'{path}//ROC-Weighted-average.png')
            plt.close()

            plt.figure(figsize=(12, 8))
            plt.plot(fpr["micro"], tpr["micro"], label=f'Micro-average ROC curve (AUC = {roc_auc["micro"]:.2f})')
            plt.plot(fpr["macro"], tpr["macro"], label=f'Macro-average ROC curve (AUC = {roc_auc["macro"]:.2f})')
            plt.plot(fpr["weighted"], tpr["weighted"],
                     label=f'Weighted-average ROC curve (AUC = {roc_auc["weighted"]:.2f})')
            plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title(f'ROC Curve on {self.args.dataset}')
            plt.legend(loc="lower right")
            plt.savefig(f'{path}//ROC.png')
            plt.close()

            # Plot Precision-Recall curves
            precision, recall, average_precision = test_metrics['precision'], test_metrics['recall'], test_metrics[
                'average_precision']
            plt.figure(figsize=(12, 8))
            plt.plot(recall["micro"], precision["micro"],
                     label=f'Micro-average PR curve (AP = {average_precision["micro"]:.2f})')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('Recall')
            plt.ylabel('Precision')
            plt.title(f'Micro-average Precision-Recall Curve on {self.args.dataset}')
            plt.legend(loc="lower left")
            plt.savefig(f'{path}//PR-Micro-average.png')
            plt.close()

            plt.figure(figsize=(12, 8))
            plt.plot(recall["macro"], precision["macro"],
                     label=f'Macro-average PR curve (AP = {average_precision["macro"]:.2f})')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('Recall')
            plt.ylabel('Precision')
            plt.title(f'Macro-average Precision-Recall Curve on {self.args.dataset}')
            plt.legend(loc="lower left")
            plt.savefig(f'{path}//PR-Macro-average.png')
            plt.close()

            plt.figure(figsize=(12, 8))
            plt.plot(recall["weighted"], precision["weighted"],
                     label=f'Weighted-average PR curve (AP = {average_precision["weighted"]:.2f})')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('Recall')
            plt.ylabel('Precision')
            plt.title(f'Weighted-average Precision-Recall Curve on {self.args.dataset}')
            plt.legend(loc="lower left")
            plt.savefig(f'{path}//PR-Weighted-average.png')
            plt.close()

            plt.figure(figsize=(12, 8))
            plt.plot(recall["micro"], precision["micro"],
                     label=f'Micro-average PR curve (AP = {average_precision["micro"]:.2f})')
            plt.plot(recall["macro"], precision["macro"],
                     label=f'Macro-average PR curve (AP = {average_precision["macro"]:.2f})')
            plt.plot(recall["weighted"], precision["weighted"],
                     label=f'Weighted-average PR curve (AP = {average_precision["weighted"]:.2f})')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('Recall')
            plt.ylabel('Precision')
            plt.title(f'Precision-Recall Curve on {self.args.dataset}')
            plt.legend(loc="lower left")
            plt.savefig(f'{path}//PR.png')
            plt.close()

            # Plot confusion matrix
            if self.args.dataset in ['emn']:
                plt.figure(figsize=(100, 80))
                locator = mdates.AutoDateLocator(minticks=8, maxticks=18)
                ax = plt.gca()
                ax.xaxis.set_major_locator(locator)
            else:
                plt.figure(figsize=(10, 8))
            sns.heatmap(test_metrics['confusion_matrix'], annot=True, fmt='g', cmap='Blues',
                        xticklabels=np.arange(test_metrics['num_classes']),
                        yticklabels=np.arange(test_metrics['num_classes']))
            plt.title(f'Confusion Matrix on {self.args.dataset}')
            plt.xlabel('Predicted Label')
            plt.ylabel('True Label')
            plt.savefig(f'{path}//confusion_matrix.png')
            plt.close()

            # Plot FNR and FPR
            plt.figure(figsize=(12, 6))
            plt.plot(['micro', 'macro', 'weighted'],
                     [test_metrics['fnr_micro'], test_metrics['fnr_macro'], test_metrics['fnr_weighted']],
                     label='False Negative Rate (FNR)', marker='o')
            plt.plot(['micro', 'macro', 'weighted'],
                     [test_metrics['fpr_micro'], test_metrics['fpr_macro'], test_metrics['fpr_weighted']],
                     label='False Positive Rate (FPR)', marker='o')
            plt.title(f'False Negative Rate and False Positive Rate on {self.args.dataset}')
            plt.xlabel('Average Type')
            plt.ylabel('Rate')
            plt.legend(framealpha=1)
            plt.savefig(f'{path}//fnr_fpr.png')
            plt.close()

            # Plot FNP and FTP
            plt.figure(figsize=(12, 6))
            plt.plot(['micro', 'macro', 'weighted'],
                     [test_metrics['fnp_micro'], test_metrics['fnp_macro'], test_metrics['fnp_weighted']],
                     label='False Negative Probability (FNP)', marker='o')
            plt.plot(['micro', 'macro', 'weighted'],
                     [test_metrics['ftp_micro'], test_metrics['ftp_macro'], test_metrics['ftp_weighted']],
                     label='False Positive Probability (FTP)', marker='o')
            plt.title(f'False Negative Probability and False Positive Probability on {self.args.dataset}')
            plt.xlabel('Average Type')
            plt.ylabel('Probability')
            plt.legend(framealpha=1)
            plt.savefig(f'{path}//fnp_ftp.png')

            plt.close('all')

            print(f'!!!!!!!!!!!!!!!!!!!!THE BEST RESULT UPDATE(END)!!!!!!!!!!!!!!!!!!!!')

        # metrics of each client.
        for i in range(len(train_metrics['num_correct'])):
            print("client: {}, training_acc: {:.6f}, training_loss: {:.6f}".format
                  (i, train_metrics['num_correct'][i] / train_metrics['num_samples'][i],
                   train_metrics['losses'][i] / train_metrics['num_samples'][i]))

        if getattr(self.args, "use_wandb", False) and wandb is not None:
            wandb.log({"Train/Acc": train_acc, "round": round_idx})
            wandb.log({"Train/Loss": train_loss, "round": round_idx})
        print('Train/Acc: {:.6f}, Train/Loss: {:.6f}'.format(train_acc, train_loss))

        if getattr(self.args, "use_wandb", False) and wandb is not None:
            wandb.log({"Test/Acc": test_acc, "round": round_idx})
            wandb.log({"Test/Loss": test_loss, "Best/Acc": best_acc, "round": round_idx})
        print('Test/Acc: {:.6f}, Test/Loss: {:.6f}, Best/Acc: {:.6f}'.format(test_acc, test_loss, best_acc))

        return best_acc

    def validate_pruning_amount(self, model, layers_pr_dict, PRi):
        total_params = 0
        pruned_params = 0

        for module in model.modules():
            if isinstance(module, nn.Conv2d) and module.weight.requires_grad:
                num_params = module.weight.data.numel()
                total_params += num_params

                pr = layers_pr_dict.get(module, 0.0)
                pruned_params += pr * num_params

        expected_pruned_params = PRi * total_params

        actual_pruned_ratio = pruned_params / total_params
        expected_pruned_ratio = PRi

        print(f"Total trainable Conv2d params: {total_params}")
        print(f"Pruned params (continuous): {pruned_params:.2f}")
        print(f"Expected pruned params: {expected_pruned_params:.2f}")
        print(f"Actual pruning ratio: {actual_pruned_ratio:.4f}")
        print(f"Expected pruning ratio: {expected_pruned_ratio:.4f}")
        print(f"Pruning ratio deviation: {(actual_pruned_ratio - expected_pruned_ratio) * 100:.2f}%")
