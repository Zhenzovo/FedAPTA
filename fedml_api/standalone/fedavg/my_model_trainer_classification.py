import logging
import os
import torch
from torch import nn
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, precision_recall_curve, roc_curve, average_precision_score, auc
from scipy import interp
from sklearn.preprocessing import label_binarize


try:
    from fedml_core.trainer.model_trainer import ModelTrainer
except ImportError:
    from FedML.fedml_core.trainer.model_trainer import ModelTrainer


class MyModelTrainer(ModelTrainer):
    def get_model_params(self):
        return self.model.cpu().state_dict()

    def get_model(self):
        return self.model.cpu()

    def set_model(self, model):
        self.model = model

    def set_model_params(self, model_parameters):
        self.model.load_state_dict(model_parameters)

    def get_params_for_pr(self, pr, model_list, n_par=None):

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
        if pr:
            for w in param_mat:
                w[-1], w[-2] = w[-2], w[-1]
        return np.copy(param_mat)

    def train(self, train_data, device, args, round_idx, alpha, local_update_last, global_update_last, global_model_param, hist_i):  # ok

        print(f'--- Training Client {self.id}')

        lr_decay_per_round = 0.998
        learning_rate = args.lr * (lr_decay_per_round ** round_idx)
        n_trn = len(train_data.dataset)
        print_per = 1
        weight_decay = 1e-3
        sch_step = 1
        sch_gamma = 1
        state_update_diff = torch.tensor(-local_update_last + global_update_last, dtype=torch.float32).cuda()
        trn_gen = train_data
        loss_fn = torch.nn.CrossEntropyLoss(reduction='sum')

        model = self.model

        if args.dataparallel == 1:
            model = nn.DataParallel(model)

        model.cuda()
        model.train()

        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=sch_step, gamma=sch_gamma)

        n_par = self.get_params_for_pr(args.pr, [model]).shape[1]

        for e in range(args.epochs):
            # Training
            epoch_loss = 0
            for batch_idx, (batch_x, batch_y) in enumerate(train_data):
                batch_x = batch_x.cuda()
                batch_y = batch_y.cuda()

                y_pred = model(batch_x)

                # Get f_i estimate
                loss_f_i = loss_fn(y_pred, batch_y.reshape(-1).long())

                loss_f_i = loss_f_i / list(batch_y.size())[0]

                local_parameter = self.get_params_for_pr(args.pr, [model], n_par)[0]
                local_parameter = torch.tensor(local_parameter, dtype=torch.float32).cuda()

                loss_cp = alpha / 2 * torch.sum((local_parameter - (global_model_param - hist_i)) * (
                            local_parameter - (global_model_param - hist_i)))
                loss_cg = torch.sum(local_parameter * state_update_diff)

                loss = loss_f_i + loss_cp + loss_cg if args.dc else loss_f_i
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters=model.parameters(), max_norm=10)  # Clip gradients to prevent exploding
                optimizer.step()
                epoch_loss += loss.item() * list(batch_y.size())[0]

            if (e + 1) % print_per == 0:
                epoch_loss /= n_trn
                if weight_decay != None:
                    # Add L2 loss to complete f_i
                    params = self.get_params_for_pr(args.pr, [model], n_par)
                    epoch_loss += (weight_decay) / 2 * np.sum(params * params)

                print("Epoch: {}, Training Loss: {:.6f}, LR: {:.6f}".format(e, epoch_loss, scheduler.get_lr()[0]))

                model.train()
            scheduler.step()

        return model

    def test(self, test_data, device, args, b_use_test_dataset):
        model = self.model

        if args.dataparallel == 1:
            model = nn.DataParallel(model)

        model.cuda()
        model.eval()

        metrics = {
            'num_correct': 0,
            'losses': 0,
            'num_samples': 0
        }

        criterion = nn.CrossEntropyLoss().cuda()

        # eva
        all_targets = []
        all_predictions = []
        all_pred_proba = []

        with torch.no_grad():
            for batch_idx, (x, target) in enumerate(test_data):
                x = x.cuda()
                target = target.cuda()
                pred = model(x)
                loss = criterion(pred, target)

                _, predicted = torch.max(pred, -1)
                correct = predicted.eq(target).sum()

                metrics['num_correct'] += correct.item()
                metrics['losses'] += loss.item() * target.size(0)
                metrics['num_samples'] += target.size(0)

                all_targets.extend(target.cpu().numpy())
                all_predictions.extend(predicted.cpu().numpy())
                all_pred_proba.append(torch.nn.functional.softmax(pred, dim=1).cpu().numpy())
        if b_use_test_dataset:
            # Compute classification metrics
            all_targets = np.array(all_targets)
            all_predictions = np.array(all_predictions)
            all_pred_proba = np.concatenate(all_pred_proba)

            confusion = confusion_matrix(all_targets, all_predictions)
            accuracy = accuracy_score(all_targets, all_predictions)
            precision_micro = precision_score(all_targets, all_predictions, average='micro')
            precision_macro = precision_score(all_targets, all_predictions, average='macro')
            precision_weighted = precision_score(all_targets, all_predictions, average='weighted')
            recall_micro = recall_score(all_targets, all_predictions, average='micro')
            recall_macro = recall_score(all_targets, all_predictions, average='macro')
            recall_weighted = recall_score(all_targets, all_predictions, average='weighted')
            f1_micro = f1_score(all_targets, all_predictions, average='micro')
            f1_macro = f1_score(all_targets, all_predictions, average='macro')
            f1_weighted = f1_score(all_targets, all_predictions, average='weighted')
            average_auc_micro = roc_auc_score(np.eye(len(np.unique(all_targets)))[all_targets], all_pred_proba, multi_class='ovr', average='micro')
            average_auc_macro = roc_auc_score(np.eye(len(np.unique(all_targets)))[all_targets], all_pred_proba, multi_class='macro', average='macro')
            average_auc_weighted = roc_auc_score(np.eye(len(np.unique(all_targets)))[all_targets], all_pred_proba, multi_class='ovr', average='weighted')

            # Compute FNR and FPR
            fnr_micro = 1 - recall_micro
            fnr_macro = 1 - recall_macro
            fnr_weighted = 1 - recall_weighted
            fpr_micro = 1 - precision_micro
            fpr_macro = 1 - precision_macro
            fpr_weighted = 1 - precision_weighted

            num_classes = len(np.unique(all_targets))
            fnp = np.zeros(num_classes)
            ftp = np.zeros(num_classes)
            class_counts = np.zeros(num_classes)

            for i in range(num_classes):
                true_positive = np.sum((all_targets == i) & (all_predictions == i))
                false_negative = np.sum((all_targets == i) & (all_predictions != i))
                false_positive = np.sum((all_targets != i) & (all_predictions == i))
                true_negative = np.sum((all_targets != i) & (all_predictions != i))

                fnp[i] = false_negative / (true_positive + false_negative) if (true_positive + false_negative) > 0 else 0
                ftp[i] = false_positive / (true_negative + false_positive) if (true_negative + false_positive) > 0 else 0
                class_counts[i] = np.sum(all_targets == i)

            # Compute micro/macro/weighted FNP and FTP
            total_true_positive = np.sum(
                [np.sum((all_targets == i) & (all_predictions == i)) for i in range(num_classes)])
            total_false_negative = np.sum(
                [np.sum((all_targets == i) & (all_predictions != i)) for i in range(num_classes)])
            total_false_positive = np.sum(
                [np.sum((all_targets != i) & (all_predictions == i)) for i in range(num_classes)])
            total_true_negative = np.sum(
                [np.sum((all_targets != i) & (all_predictions != i)) for i in range(num_classes)])

            fnp_micro_avg = total_false_negative / (total_true_positive + total_false_negative) if (total_true_positive + total_false_negative) > 0 else 0
            ftp_micro_avg = total_false_positive / (total_true_negative + total_false_positive) if (total_true_negative + total_false_positive) > 0 else 0

            fnp_macro_avg = np.mean(fnp)
            ftp_macro_avg = np.mean(ftp)

            total_samples = np.sum(class_counts)
            fnp_weighted_avg = np.sum(fnp * class_counts) / total_samples
            ftp_weighted_avg = np.sum(ftp * class_counts) / total_samples

            # Binarize labels for multi-class ROC and PR curves
            all_targets_bin = label_binarize(all_targets, classes=range(num_classes))

            fpr = dict()
            tpr = dict()
            roc_auc = dict()
            precision = dict()
            recall = dict()
            average_precision = dict()

            for i in range(num_classes):
                fpr[i], tpr[i], _ = roc_curve(all_targets_bin[:, i], all_pred_proba[:, i])
                roc_auc[i] = auc(fpr[i], tpr[i])
                precision[i], recall[i], _ = precision_recall_curve(all_targets_bin[:, i], all_pred_proba[:, i])
                average_precision[i] = average_precision_score(all_targets_bin[:, i], all_pred_proba[:, i])

            # Micro-average ROC and PR curves
            fpr["micro"], tpr["micro"], _ = roc_curve(all_targets_bin.ravel(), all_pred_proba.ravel())
            roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
            precision["micro"], recall["micro"], _ = precision_recall_curve(all_targets_bin.ravel(),
                                                                            all_pred_proba.ravel())
            average_precision["micro"] = average_precision_score(all_targets_bin, all_pred_proba, average="micro")

            # Macro-average ROC and PR curves
            all_fpr = np.unique(np.concatenate([fpr[i] for i in range(num_classes)]))
            mean_tpr = np.zeros_like(all_fpr)
            for i in range(num_classes):
                mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
            mean_tpr /= num_classes
            fpr["macro"] = all_fpr
            tpr["macro"] = mean_tpr
            roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

            all_recall = np.unique(np.concatenate([recall[i] for i in range(num_classes)]))
            mean_precision = np.zeros_like(all_recall)
            for i in range(num_classes):
                mean_precision += np.interp(all_recall, recall[i][::-1], precision[i][::-1])
            mean_precision /= num_classes
            precision["macro"] = mean_precision
            recall["macro"] = all_recall
            average_precision["macro"] = average_precision_score(all_targets_bin, all_pred_proba, average="macro")

            # Weighted-average ROC and PR curves
            weights = np.bincount(all_targets) / len(all_targets)
            fpr["weighted"] = all_fpr
            tpr["weighted"] = np.zeros_like(all_fpr)
            for i in range(num_classes):
                tpr["weighted"] += np.interp(all_fpr, fpr[i], tpr[i]) * weights[i]
            roc_auc["weighted"] = auc(fpr["weighted"], tpr["weighted"])

            precision["weighted"] = np.zeros_like(all_recall)
            for i in range(num_classes):
                precision["weighted"] += np.interp(all_recall, recall[i][::-1], precision[i][::-1]) * weights[i]
            recall["weighted"] = all_recall
            average_precision["weighted"] = average_precision_score(all_targets_bin, all_pred_proba, average="weighted")

            metrics.update({
                'confusion_matrix': confusion,
                'accuracy': accuracy,
                'precision_micro': precision_micro,
                'precision_macro': precision_macro,
                'precision_weighted': precision_weighted,
                'recall_micro': recall_micro,
                'recall_macro': recall_macro,
                'recall_weighted': recall_weighted,
                'f1_micro': f1_micro,
                'f1_macro': f1_macro,
                'f1_weighted': f1_weighted,
                'auc_micro': average_auc_micro,
                'auc_macro': average_auc_macro,
                'auc_weighted': average_auc_weighted,
                'fnr_micro': fnr_micro,
                'fnr_macro': fnr_macro,
                'fnr_weighted': fnr_weighted,
                'fpr_micro': fpr_micro,
                'fpr_macro': fpr_macro,
                'fpr_weighted': fpr_weighted,
                'fnp_micro': fnp_micro_avg,
                'fnp_macro': fnp_macro_avg,
                'fnp_weighted': fnp_weighted_avg,
                'ftp_micro': ftp_micro_avg,
                'ftp_macro': ftp_macro_avg,
                'ftp_weighted': ftp_weighted_avg,
                'num_classes': num_classes,
                'fpr': fpr,
                'tpr': tpr,
                'roc_auc': roc_auc,
                'precision': precision,
                'recall': recall,
                'average_precision': average_precision
            })

        return metrics






    def test_on_the_server(self, train_data_local_dict, test_data_local_dict, device, args=None) -> bool:
        return False
