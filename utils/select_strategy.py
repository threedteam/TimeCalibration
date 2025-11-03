import numpy as np
from collections import defaultdict

class SelectStrategy:
    def __init__(self, all_timestamps=None, test_pre=None):
        self.all_timestamps = all_timestamps
        self.preds = test_pre.cpu().numpy().squeeze(axis=2)  # 去除最后一个维度


    def find_closest_predictions(self, trues_segments):
        self.all_timestamps = np.concatenate(self.all_timestamps, axis=0)
        print(self.all_timestamps.shape)
        time_to_preds = defaultdict(list)
        for sample_idx in range(465):  # 遍历每个样本
            for step_idx in range(24):  # 遍历该样本的24个预测步长
                timestamp = self.all_timestamps[sample_idx, step_idx]  # 当前预测值的真实时间戳
                timestamp = tuple(timestamp)
                pred_val = self.preds[sample_idx, step_idx]  # 当前预测值（逆归一化后）
                time_to_preds[timestamp].append(pred_val)  # 同一时间戳的预测值存入同一列表
        # 确保真实值数量与时间戳数量匹配
        assert len(trues_segments) == len(time_to_preds), "真实值数量与时间戳数量不匹配"

        closest_predictions = []
        index = []

        # 按时间戳顺序遍历（与sorted(time_to_preds.items())一致）
        for (timestamp, pred_list), true_val in zip(time_to_preds.items(), trues_segments):
            pred_array = np.array(pred_list)
            abs_diff = np.abs(pred_array - true_val)
            # 找到最小差值的索引
            min_idx = np.argmin(abs_diff)
            index.append(min_idx)
            # 获取最接近的预测值
            closest_pred = pred_array[min_idx]
            closest_predictions.append(closest_pred)

        return closest_predictions, index
    
    
    def ArithmeticMean(self):
        self.all_timestamps = np.concatenate(self.all_timestamps, axis=0)
        time_to_preds = defaultdict(list)
        for sample_idx in range(465):  # 遍历每个样本
            for step_idx in range(24):  # 遍历该样本的24个预测步长
                timestamp = self.all_timestamps[sample_idx, step_idx]  # 当前预测值的真实时间戳
                timestamp = tuple(timestamp)
                pred_val = self.preds[sample_idx, step_idx]  # 当前预测值（逆归一化后）
                time_to_preds[timestamp].append(pred_val)  # 同一时间戳的预测值存入同一列表
        # 对每个时间戳求平均
        merged_predictions = []
        for timestamp, pred_list in sorted(time_to_preds.items()):  # 按时间戳排序
            avg_val = np.mean(pred_list)  # 该时间点所有预测值的平均值
            merged_predictions.append(avg_val)

        return merged_predictions