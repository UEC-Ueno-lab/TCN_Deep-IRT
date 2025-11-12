import numpy as np
from numpy.core.arrayprint import format_float_scientific
import torch
import gzip
import json
import time
import pandas as pd
import random
import yaml
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter
from utils import open_json, dump_json, compute_auc, compute_accuracy,compute_kappa_f1_score, result_save
from dataset import Dataset, my_collate
from model import  DeepTsutsumi, ConvMem01
# DKVMN, ConvMem02, ConvMem03, ConvHyper, ConvMemhyper01, ConvMemDouble, ConvMemTune
# from model2 import ConvMemItem01, ConvMultiLayer01, ConvTheta01, SimpleTCN
# from model_akt import AttentionModel
# from model_window import Conv_L8, Conv_L7, Conv_L6, Conv_L5, Conv_L4, Conv_L3, Conv_L2, Conv_L1
from train import train_model
import os
from config import create_parser
from dataset import DATA, PID_DATA, make_mask

params = create_parser()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if __name__ == "__main__":
    params = create_parser()
    params = create_parser()
    # make output directory
    if not os.path.exists(params.out_dir):
        os.makedirs(params.out_dir)

    train_data_path = params.input_path+params.data_name+"_train"+str(params.fold)+".csv"
    valid_data_path = params.input_path+params.data_name+"_valid"+str(params.fold)+".csv"
    test_data_path = params.input_path+params.data_name+"_test"+str(params.fold)+".csv"
    
    if params.data_name in {"junyi", "statics", "assist2015", "assist2017", "assist2009_updated"}:
        dat = DATA(n_question=params.n_question,
                    seqlen=params.seqlen, separate_char=',')
    else:
        dat = PID_DATA(
            n_question=params.n_question,
            n_subject=params.n_subject,
            seqlen=params.seqlen, separate_char=',')

    train_q_data, train_pid, train_qa_data, train_a_data = dat.load_data(train_data_path)
    train_mask_a, train_mask_skill = make_mask(train_q_data, train_a_data, train_pid)
    valid_q_data, valid_pid, valid_qa_data, valid_a_data = dat.load_data(valid_data_path)
    valid_mask_a, valid_mask_skill = make_mask(valid_q_data, valid_a_data, valid_pid)
    print(valid_data_path)
    print(valid_q_data.shape)

    # train_dataset, val_dataset, test_dataset = Dataset(train_data), Dataset(val_data), Dataset(test_data)
    train_dataset = Dataset(
        train_q_data, train_pid, train_qa_data, train_a_data, train_mask_a, train_mask_skill
    )
    valid_dataset = Dataset(
        valid_q_data, valid_pid, valid_qa_data, valid_a_data,
        valid_mask_a, valid_mask_skill
    )
    
    collate_fn = my_collate()
    num_workers = 2
    bs = params.batch_size


    if "simu_item" in params.data_name:
        test_dataset = Dataset(
            valid_q_data, valid_pid, valid_qa_data, valid_a_data,
            valid_mask_a, valid_mask_skill
        )
        test_loader = torch.utils.data.DataLoader(
        test_dataset,  collate_fn=collate_fn, batch_size=128,
        num_workers=num_workers, shuffle=False, drop_last=False)
    else:
        test_q_data, test_pid, test_qa_data, test_a_data = dat.load_data(test_data_path)
        test_mask_a, test_mask_skill = make_mask(test_q_data, test_a_data, test_pid)
        test_dataset = Dataset(
             test_q_data, test_pid, test_qa_data, test_a_data,
            test_mask_a, test_mask_skill
        )
        test_loader = torch.utils.data.DataLoader(
        test_dataset,  collate_fn=collate_fn, batch_size=bs,
        num_workers=num_workers, shuffle=False, drop_last=False)

    print(bs)
    print(f"data:{params.dataset}, fold:{params.fold}")
    train_loader = torch.utils.data.DataLoader(
        train_dataset,  collate_fn=collate_fn, batch_size=bs,
        num_workers=num_workers, shuffle=True, drop_last=False)
    
    valid_loader = torch.utils.data.DataLoader(
        valid_dataset,  collate_fn=collate_fn, batch_size=bs,
        num_workers=num_workers, shuffle=False, drop_last=False)

        
    if params.model_type=="dkvmn":
        model = DKVMN(
            n_question=params.n_question,
            n_subject=params.n_subject,
            s_dim=params.s_dim,
            hidden_dim=params.hidden_dim,
            q_dim=params.q_dim,
            dropout=0.25).to(device)
    elif params.model_type=="window_exp":
        m_list = [Conv_L1, Conv_L2, Conv_L3, Conv_L4, Conv_L5, Conv_L6, Conv_L7, Conv_L8]
        model = m_list[params.conv_nlayer-1](
            n_question=params.n_question,
            n_subject=params.n_subject,
            s_dim=params.s_dim,
            hidden_dim=params.hidden_dim,
            q_dim=params.q_dim,
            dropout=0.25).to(device)
    elif params.model_type=="tsutsumi":
        model = DeepTsutsumi(
            n_question=params.n_question,
            n_subject=params.n_subject,
            s_dim=params.s_dim,
            hidden_dim=params.hidden_dim,
            q_dim=params.q_dim,
            dropout=0.25).to(device)
    elif params.model_type=="convmem01":
        model = ConvMem01(
            n_question=params.n_question,
            n_subject=params.n_subject,
            s_dim=params.s_dim,
            hidden_dim=params.hidden_dim,
            q_dim=params.q_dim,
            dropout=0.25).to(device)
    elif params.model_type=="convmem02":
        model = ConvMem02(
            n_question=params.n_question,
            n_subject=params.n_subject,
            s_dim=params.s_dim,
            hidden_dim=params.hidden_dim,
            q_dim=params.q_dim,
            dropout=0.25).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=params.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=params.step_size, gamma=0.8)

    # TensorBoardのログディレクトリを設定（タイムスタンプ付き）
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    log_dir = f"runs/{params.data_name}_fold{params.fold}_si{params.skill_item}/{timestamp}"
    writer = SummaryWriter(log_dir)
    print(f"TensorBoard logging to: {log_dir}")
    
    for epoch in range(params.epochs):
        train_model(params, model, train_loader, valid_loader, test_loader, optimizer, scheduler, epoch)
        
        # エポックごとの記録を保存
        from train import test_model
        
        # 訓練データでの評価
        model.eval()
        train_res = test_model(model, train_loader)
        
        # 検証データでの評価
        val_res = test_model(model, valid_loader)
        model.train()
        
        # TensorBoardにログを記録
        writer.add_scalar('Loss/train', train_res['loss'], epoch)
        writer.add_scalar('Loss/valid', val_res['loss'], epoch)
        writer.add_scalar('AUC/train', train_res['auc'], epoch)
        writer.add_scalar('AUC/valid', val_res['auc'], epoch)
        writer.add_scalar('Accuracy/train', train_res['acc'], epoch)
        writer.add_scalar('Accuracy/valid', val_res['acc'], epoch)
        
        print(f"Epoch {epoch+1}/{params.epochs} - Train Loss: {train_res['loss']:.4f}, Val Loss: {val_res['loss']:.4f}, Val AUC: {val_res['auc']:.4f}")
    
    writer.close()
    print(f"TensorBoard logs saved. Run: tensorboard --logdir=runs")
    
    # 最終的なテストデータでの予測確率を保存
    from train import test_auc, test_accuracy, test_loss, test_model
    model.eval()
    final_test_res = test_model(model, test_loader)
    
    # 予測確率と正解ラベルを保存
    predictions_data = {
        'predictions': final_test_res['predictions'],  # 予測確率 (0~1)
        'targets': final_test_res['targets'],          # 正解ラベル (0 or 1)
        'theta': final_test_res['theta']               # 学習者の能力パラメータ
    }
    # 予測・結果保存用の出力先: runs/<data_name><fold>_si<skill>/<timestamp>/
    pred_dir = f"runs/{params.data_name}{params.fold}_si{params.skill_item}/{timestamp}"
    os.makedirs(pred_dir, exist_ok=True)
    np.save(os.path.join(pred_dir, params.save_name + "_predictions.npy"), predictions_data)
    print(f"Predictions saved to {os.path.join(pred_dir, params.save_name + '_predictions.npy')}")
    
    # CSV形式でも保存（見やすい形式）
    predictions_df = pd.DataFrame({
        'prediction_probability': final_test_res['predictions'],
        'actual_answer': final_test_res['targets'].astype(int)
    })
    predictions_df.to_csv(os.path.join(pred_dir, params.save_name + "_predictions.csv"), index=False)
    print(f"Predictions CSV saved to {os.path.join(pred_dir, params.save_name + '_predictions.csv')}")
    
    from train import test_auc, test_accuracy, test_loss
    with open(os.path.join(pred_dir, params.save_name+"result.log"), mode='w') as f:
                s = f"test_auc, test_acc, test_loss = {test_auc}, {test_accuracy}, {test_loss}\n"
                f.write(s)
    result_save(os.path.join(pred_dir, params.save_name+"result.json"), params.fold, test_auc, test_accuracy, test_loss)
    print("done")
