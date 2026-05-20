import time
import math

import torch
import torch.nn as nn
from . import utils

def compute_loss(Y_true, treatments, results, idx_trn, idx_select, device):
    # binary
    y1_true = Y_true[1]
    y0_true = Y_true[0]
    rep = results['rep']
    y1_pred = results['y1_pred']
    y0_pred = results['y0_pred']
    yf_pred =  torch.where(treatments > 0, y1_pred, y0_pred)

    # balancing
    num_balance_max = 2000  # max num of instances used for balancing
    idx_balance = idx_select if len(idx_select) < num_balance_max else idx_select[: num_balance_max]
    rep_t1, rep_t0 = rep[idx_balance][(treatments[idx_balance] > 0).nonzero()], rep[idx_balance][(treatments[idx_balance] < 1).nonzero()]

    # wass1 distance
    dist, _ = utils.wasserstein(rep_t1, rep_t0, device, cuda=True)

    # potential outcome prediction
    YF = torch.where(treatments > 0, y1_true, y0_true)

    # norm y
    YF_select = YF[idx_select]

    # loss: (Y-Y_hat)^2 + alpha * w-dist
    loss_mse = torch.nn.MSELoss()
    loss_y = loss_mse(yf_pred[idx_select], YF_select)

    loss = loss_y + 1e-2 * dist

    loss_result = {
        'loss': loss, 'loss_y': loss_y, 'loss_b': dist
    }

    return loss_result

def evaluate(Y_true, treatments, results, idx_trn, idx_select, keep_orin_ite=False):
    y1_true, y0_true = Y_true[1], Y_true[0]

    y1_pred = results['y1_pred']
    y0_pred = results['y0_pred']

    # potential outcome prediction
    YF = torch.where(treatments > 0, y1_true, y0_true)

    ITE_pred = y1_pred - y0_pred
    ITE_true = y1_true - y0_true

    # metrics
    n_select = len(idx_select)
    ate = (torch.abs((ITE_pred[idx_select] - ITE_true[idx_select]).mean())).item()
    pehe = math.sqrt(((ITE_pred[idx_select] - ITE_true[idx_select]) * (ITE_pred[idx_select] - ITE_true[idx_select])).sum().data / n_select)

    RMSE_Y1 = torch.sqrt(torch.mean(torch.pow(y1_true[idx_select] - y1_pred[idx_select], 2))).item()
    RMSE_Y0 = torch.sqrt(torch.mean(torch.pow(y0_true[idx_select] - y0_pred[idx_select], 2))).item()

    eval_results = {'pehe': pehe, 'ate': ate, 'RMSE_Y1': RMSE_Y1, 'RMSE_Y0': RMSE_Y0}
    if keep_orin_ite:
        eval_results['ITE_pred'] = ITE_pred

    return eval_results

def report_info(epoch, time_begin, loss_results_train, eval_results_val, eval_results_tst):
    loss_train = loss_results_train['loss']
    loss_y = loss_results_train['loss_y']
    loss_b = loss_results_train['loss_b']
    pehe_val, ate_val = eval_results_val['pehe'], eval_results_val['ate']
    pehe_tst, ate_tst, RMSE_Y1_tst, RMSE_Y0_tst = eval_results_tst['pehe'], eval_results_tst['ate'], eval_results_tst['RMSE_Y1'], eval_results_tst['RMSE_Y0']

    print('Epoch: {:04d}'.format(epoch + 1),
            'loss_train: {:.4f}'.format(loss_train.item()),
            'pehe_tst: {:.4f}'.format(pehe_tst),
            'ate_tst: {:.4f} '.format(ate_tst),
            'time: {:.4f}s'.format(time.time() - time_begin)
          )

def train(epochs, model, optimizer, features, treatments, hyperedge_index, Y_true, idx_trn, idx_val, idx_tst):
    time_begin = time.time()
    print("start training!")

    for k in range(epochs):  # epoch
        model.train()
        optimizer.zero_grad()

        # forward
        results = model(features, treatments, hyperedge_index)

        # loss
        loss_results_train = compute_loss(Y_true, treatments, results, idx_trn, idx_trn)
        loss_train = loss_results_train['loss']

        loss_train.backward()
        optimizer.step()

        nn.utils.clip_grad_norm(model.parameters(), 1.)

        if k % 100 == 0:
            # evaluate
            model.eval()
            results = model(features, treatments, hyperedge_index)
            eval_results_val = evaluate(Y_true, treatments, results, idx_trn, idx_val)
            eval_results_tst = evaluate(Y_true, treatments, results, idx_trn, idx_tst)

            report_info(k, time_begin, loss_results_train, eval_results_val, eval_results_tst)
    return

def test(model, features, treatments, hyperedge_index, Y_true, idx_trn, idx_select, keep_orin_ite=False):
    model.eval()

    results = model(features, treatments, hyperedge_index)
    eval_results = evaluate(Y_true, treatments, results, idx_trn, idx_select, keep_orin_ite)

    pehe = eval_results['pehe']
    ate = eval_results['ate']
    RMSE_Y1_tst, RMSE_Y0_tst = eval_results['RMSE_Y1'], eval_results['RMSE_Y0']

    print('test results: ',
          'RMSE_Y1_tst: {:.4f}'.format(RMSE_Y1_tst),
          'RMSE_Y0_tst: {:.4f} '.format(RMSE_Y0_tst),
        'pehe_tst: {:.4f}'.format(pehe),
        'ate_tst: {:.4f} '.format(ate))

    return eval_results
