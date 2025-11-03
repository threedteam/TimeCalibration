import os
import pandas as pd
import torch
from torch.utils.data import Dataset
import warnings
import h5py
warnings.filterwarnings('ignore')


class Dataset_Monica(Dataset):
    def __init__(self,
        root_path="dataset/input_data",
        flag="train",
        timeenc=0,
        seq_len=24,
        pre_len=24,
        prompt_type=1,
    ):
        assert flag in ["train", "test", "val"]
        if flag == 'train':
            self.data_path = "train.csv"
        elif flag == 'test':
            self.data_path = "test.csv"
        else:
            self.data_path = "val.csv"
            
        self.seq_len = seq_len
        self.pre_len = pre_len

        type_map = {"train": 0, "val": 1, "test": 2}
        self.set_type = type_map[flag]
        
        self.root_path = root_path
        self.data_path = os.path.join(self.root_path, self.data_path)
        self.timeenc = timeenc
        self.flag = flag
        self.prompt_type = prompt_type
        self.embed_path = os.path.join('./Embeddings', f'prompt{self.prompt_type}', self.flag)

        self.__read_data__()
        
        self.enc_in = self.data_x.shape[-1]
        self.tot_len = (
            len(self.data_x) - self.seq_len + 1
        )


    def __read_data__(self):
        df_raw = pd.read_csv(self.data_path)
        df_raw = pd.DataFrame(df_raw)

        df_data = df_raw[['MONICA_PM_2_5', 'LM02_PM_2_5']]
        datax = df_data[['MONICA_PM_2_5']].values
        datay = df_data[['LM02_PM_2_5']].values
        
        df_stamp = df_raw[['Timestamp_str']]
        df_stamp['Timestamp_str'] = pd.to_datetime(df_stamp['Timestamp_str'])

        if self.timeenc == 0:
            df_stamp['year'] = df_stamp['Timestamp_str'].dt.year
            df_stamp['month'] = df_stamp['Timestamp_str'].dt.month
            df_stamp['day'] = df_stamp['Timestamp_str'].dt.day
            df_stamp['weekday'] = df_stamp['Timestamp_str'].dt.weekday
            df_stamp['hour'] = df_stamp['Timestamp_str'].dt.hour 
            df_stamp['minute'] = df_stamp['Timestamp_str'].dt.minute 
            self.data_stamp = df_stamp.drop(['Timestamp_str'], axis=1).values
        else:
            data_stamp = df_stamp["Timestamp_str"].dt.strftime("%Y%m%d%H").astype(int).values

        self.data_x = datax[:]
        self.data_y = datay[:]
        
        
    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        y_begin = index
        y_end = y_begin + self.pre_len
        
        seq_x = self.data_x[s_begin:s_end, :]
        seq_y = self.data_y[y_begin:y_end, :]

        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[y_begin:y_end]
        
        embeddings_stack = []
        embed_file = os.path.join(self.embed_path, f"{index}.h5")
        if os.path.exists(embed_file):
            with h5py.File(embed_file, 'r') as hf:
                embed_data = hf['embeddings'][:] # type: ignore
                embed_tensor = torch.from_numpy(embed_data)
                embeddings_stack.append(embed_tensor.squeeze(0))
        else:
            raise FileNotFoundError(f"No embeddings file: {embed_file}, please save embeddings first.")

        embeddings = torch.stack(embeddings_stack, dim=-1).squeeze(-1)

        return seq_x, seq_y, seq_x_mark, seq_y_mark, embeddings

    def __len__(self):
        return self.tot_len
    
    