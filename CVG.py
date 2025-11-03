import torch
import numpy as np
from models.TimeCMA import Dual
from data_provider.data_loader_emb import Dataset_Monica
from models.VGG16 import VGGPredictionSelector
from models.BP import BPPredictionSelector
from utils.metrics_calculation import calculate_metrics
from utils.select_strategy import SelectStrategy
from torch.utils.data import DataLoader
import os
import pandas as pd
from collections import defaultdict


def create_time_mapping(test_pre, all_timestamps, test_real=None):
    all_timestamps = np.concatenate(all_timestamps, axis=0)
    time_to_preds = defaultdict(list)
    time_to_real = {}
    if isinstance(test_pre, torch.Tensor):
        test_pre = test_pre.cpu().numpy()

    if test_pre.ndim == 3:
        test_pre = test_pre.squeeze(2)

    num_samples, pred_length = test_pre.shape

    for sample_idx in range(num_samples):
        for step_idx in range(pred_length):
            timestamp = tuple(all_timestamps[sample_idx, step_idx])
            pred_val = test_pre[sample_idx, step_idx]
            time_to_preds[timestamp].append(pred_val)

    if test_real is not None:
        real_index = 0
        for timestamp in time_to_preds:
            if real_index < len(test_real):
                time_to_real[timestamp] = test_real[real_index]
                real_index += 1

    return time_to_preds, time_to_real


class Predictor:
    def __init__(self, args, device):
        self.model = Dual(
            device=device,
            channel=args.channel,
            num_nodes=args.num_nodes,
            seq_len=args.seq_len,
            pre_len=args.pre_len,
            dropout_n=args.dropout_n,
            d_llm=args.d_llm,
            e_layer=args.e_layer,
            d_layer=args.d_layer,
            head=args.head,
        )
        model_path = f'checkpoints/best_model_{args.prompt_type}.pth'
        self.model.load_state_dict(torch.load(model_path, map_location=device))
        self.model.to(device)
        self.model.eval()
        self.device = device
        self.args = args

    def predict(self, test_loader):
        test_outputs = []
        test_y = []
        all_pred_timestamps = []
        for iter, (x, y, x_mark, y_mark, embeddings) in enumerate(test_loader):
            testx = torch.Tensor(x).float().to(self.device)
            testy = torch.Tensor(y).float().to(self.device)
            testx_mark = torch.Tensor(x_mark).float().to(self.device)
            test_embedding = torch.Tensor(embeddings).float().to(self.device)

            with torch.no_grad():
                preds = self.model(testx, test_embedding)
            test_outputs.append(preds)
            test_y.append(testy)

            batch_timestamps = y_mark.cpu().numpy()
            all_pred_timestamps.append(batch_timestamps)

        test_pre = torch.cat(test_outputs, dim=0)
        test_real = torch.cat(test_y, dim=0)
        return test_pre, test_real, all_pred_timestamps


def CVG(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    for ptype in [1]:
        args.prompt_type = ptype

        predictor = Predictor(args, device)

        test_set = Dataset_Monica(root_path=args.data_path, flag='test', seq_len=args.seq_len, pre_len=args.pre_len, prompt_type=args.prompt_type)
        val_set = Dataset_Monica(root_path=args.data_path, flag='val', seq_len=args.seq_len, pre_len=args.pre_len, prompt_type=args.prompt_type)

        test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, drop_last=False,
                                num_workers=args.num_workers)
        val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, drop_last=False,
                                num_workers=args.num_workers)

        val_path = os.path.join(args.data_path, 'val.csv')
        data = pd.read_csv(val_path)
        val_trues_segments = data.iloc[:, 2].values
        test_path = os.path.join(args.data_path, 'test.csv')
        data = pd.read_csv(test_path)
        trues_segments = data.iloc[:, 2].values

        val_pre, val_real, all_val_timestamps = predictor.predict(val_loader)
        test_pre, test_real, all_test_timestamps = predictor.predict(test_loader)

        Selection = SelectStrategy(all_timestamps=all_test_timestamps, test_pre=test_pre)

        time_val_preds, time_val_real = create_time_mapping(val_pre, all_val_timestamps, val_trues_segments)
        time_test_preds, time_to_real = create_time_mapping(test_pre, all_test_timestamps)

        timestamps = list(time_val_preds.keys())
        split_idx = int(len(timestamps) * 0.8)
        train_timestamps = timestamps[:split_idx]
        val_timestamps = timestamps[split_idx:]
        time_to_preds_train = {ts: time_val_preds[ts] for ts in train_timestamps}
        time_to_real_train = {ts: time_val_real.get(ts, 0) for ts in train_timestamps}
        time_to_preds_val = {ts: time_val_preds[ts] for ts in val_timestamps}
        time_to_real_val = {ts: time_val_real.get(ts, 0) for ts in val_timestamps}

        mse = 0
        mae = 0
        r2 = 0
        selected_preds = []
        print(f"Prompt Type: {args.prompt_type}")
        if args.seleStr == 1:
            # VGG16
            selector = VGGPredictionSelector(dropout=0.3, batch_size=16, epochs=100)
            selector.train(time_to_preds_train, time_to_real_train, time_to_preds_val, time_to_real_val)
            selected_preds = selector.apply_to_dataset(time_test_preds)
            
            mae, mse, r2 = calculate_metrics(trues_segments, selected_preds)
            print(f"VGG16----MSE: {mse:.2f}  MAE: {mae:.2f}  R²: {r2:.2f}")
            
        elif args.seleStr == 2:
            # BP
            selector = BPPredictionSelector(hidden_size=100, batch_size=16, dropout_rate=0.1, epochs=100)
            selector.train(time_to_preds_train, time_to_real_train, time_to_preds_val, time_to_real_val)
            selected_preds = selector.apply_to_dataset(time_test_preds)

            mae, mse, r2 = calculate_metrics(trues_segments, selected_preds)
            print(f"BP----SE: {mse:.2f}  MAE: {mae:.2f}  R²: {r2:.2f}")

        elif args.seleStr == 3:
            Selection = SelectStrategy(all_timestamps=all_test_timestamps, test_pre=test_pre)
            selected_preds, idx = Selection.find_closest_predictions(trues_segments)
            mae, mse, r2 = calculate_metrics(trues_segments, selected_preds)
            print(f"LastGenerated----MSE: {mse:.2f}  MAE: {mae:.2f}  R²: {r2:.2f}")

        elif args.seleStr == 4:
            Selection = SelectStrategy(all_timestamps=all_test_timestamps, test_pre=test_pre)
            selected_preds = Selection.ArithmeticMean()
            mae4, mse4, r24 = calculate_metrics(trues_segments, selected_preds)
            print(f"ArithmeticMean-----MAE:{mae4:.2f},MSE:{mse4:.2f},R2:{r24:.2f}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, default='./dataset/input_data/')   
    parser.add_argument('--channel', type=int)
    parser.add_argument('--num_nodes', type=int)
    parser.add_argument('--seq_len', type=int)
    parser.add_argument('--pre_len', type=int)
    parser.add_argument('--dropout_n', type=float, default=0.1)
    parser.add_argument('--d_llm', type=int)
    parser.add_argument('--e_layer', type=int)
    parser.add_argument('--d_layer', type=int)
    parser.add_argument('--head', type=int)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=1)
    parser.add_argument('--prompt_type', type=int, default=1)
    parser.add_argument('--seleStr', type=int, default=1)
    
    args = parser.parse_args()
    CVG(args)
    
    