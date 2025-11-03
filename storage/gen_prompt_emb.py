import torch
import torch.nn as nn
from transformers import AutoProcessor, AutoModel # type: ignore
from datetime import datetime
import math
import numpy as np


class GenPromptEmb(nn.Module):
    def __init__(
            self,
            model_name="LLM/Qwen1.5-1.8B-Chat/",
            device='cuda:0',
            input_len=24,
            divide='train',
            prompt_type=1
    ):
        super(GenPromptEmb, self).__init__()
        self.device = device
        self.input_len = input_len
        self.model_name = model_name
        self.len = self.input_len - 1
        self.divide = divide,
        self.prompt_type = prompt_type

        self.model = AutoModel.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16,
            trust_remote_code=True
        ).to(device)

        self.processor = AutoProcessor.from_pretrained(
            self.model_name,
            trust_remote_code=True
        )

        print(f"loading llm model: {self.model_name}")

        self.d_model = self.model.config.hidden_size

    def forward(self, tokenized_prompt):
        with torch.no_grad():
            prompt_embeddings = self.model(tokenized_prompt).last_hidden_state
        return prompt_embeddings

    def _prepare_prompt(self, input_template, in_data, in_true, in_data_mark, i, j):
        in_prompt = input_template

        values = in_data[i, :, j].flatten().tolist()
        values_str = ", ".join([f"{value:.2f}" for value in values])
        y = in_true[i, :, j].flatten().tolist()
        y_str = ", ".join([f"{value:.2f}" for value in y])

        trends = torch.sum(torch.diff(in_data[i, :, j].flatten()))
        trends_str = f"{trends.item():.2f}"
        n = len(values)
        means = sum(values) / n
        means_str = f"{means:.2f}"
        variance = sum((x - means) ** 2 for x in values) / (n - 1)
        std = math.sqrt(variance)
        std_str = f"{std:.2f}"
        def hurst_rs(series):
            series = np.array(series)
            N = len(series)

            mean_val = np.mean(series)
            deviate = series - mean_val
            cum_deviation = np.cumsum(deviate)

            R = np.max(cum_deviation) - np.min(cum_deviation)

            S = np.std(series, ddof=1)

            if S == 0:
                return 0.5
            H = np.log(R / S) / np.log(N)
            return H

        H = hurst_rs(values)
 
        start_date = f"{int(in_data_mark[i, 0, 2]):02d}/{int(in_data_mark[i, 0, 1]):02d}/{int(in_data_mark[i, 0, 0]):04d} {int(in_data_mark[i, 0, 4]):02d}:{int(in_data_mark[i, 0, 5]):02d}"
        end_date = f"{int(in_data_mark[i, self.len, 2]):02d}/{int(in_data_mark[i, self.len, 1]):02d}/{int(in_data_mark[i, self.len, 0]):04d} {int(in_data_mark[i, self.len, 4]):02d}:{int(in_data_mark[i, self.len, 5]):02d}"

        start_dt = datetime.strptime(start_date.split()[0], "%d/%m/%Y")

        try:
            if datetime(2021, 2, 5) <= start_dt <= datetime(2021, 3, 2):
                distance = 20
            elif datetime(2021, 8, 24) <= start_dt <= datetime(2021, 9, 14):
                distance = 25
            elif datetime(2022, 2, 9) <= start_dt <= datetime(2022, 3, 3):
                distance = 50
            else:
                raise ValueError(f"{start_dt} is Wrong Time!")
        except:
            print(f"{start_dt} is Wrong Time!")

        in_prompt = input_template
        if "[x1, ..., xn]" in in_prompt:
            in_prompt = in_prompt.replace("[x1, ..., xn]", '<' + values_str + '>')
        
        if "[y1, ..., yn]" in in_prompt:
            in_prompt = in_prompt.replace("[y1, ..., yn]", '<' + y_str + '>')
        
        if "[means]" in in_prompt:
            in_prompt = in_prompt.replace("[means]", means_str)
        
        if "[std]" in in_prompt:
            in_prompt = in_prompt.replace("[std]", std_str)
            
        if "[trends]" in in_prompt:
            in_prompt = in_prompt.replace("[trends]", trends_str)
        
        if "[t1]" and "[t2]" in in_prompt:
            in_prompt = in_prompt.replace("[t1]", start_date).replace("[t2]", end_date)
            
        if "[d]" in in_prompt:
            in_prompt = in_prompt.replace("[d]", str(distance))
            
        if "[H]" in in_prompt:
            in_prompt = in_prompt.replace("[H]", f"{H:.2f}")
        
        if "<persistent/mean-reverting/random>" in in_prompt:
            if 0.6 < H <= 1:
                in_prompt = in_prompt.replace("<persistent/mean-reverting/random>", "persistent")
            elif 0 <= H < 0.4:
                in_prompt = in_prompt.replace("<persistent/mean-reverting/random>", "mean-reverting")
            elif 0.4 <= H <= 0.6:
                in_prompt = in_prompt.replace("<persistent/mean-reverting/random>", "random")
            else:
                print(f"hurst {H} is Wrong!")

        if "<expected level>" in in_prompt:
            d1 = 10
            d2 = 30
            if distance <= d1:
                in_prompt = in_prompt.replace("<expected level>", "low")
            elif distance <= d2:
                in_prompt = in_prompt.replace("<expected level>", "medium")
            else:
                in_prompt = in_prompt.replace("<expected level>", "high")
        
        if "[qdis]" in in_prompt:
            d1 = 10
            d2 = 30
            if distance <= d1:
                in_prompt = in_prompt.replace("[qdis]", "close")
            elif distance <= d2:
                in_prompt = in_prompt.replace("[qdis]", "medium")
            else:
                in_prompt = in_prompt.replace("[qdis]", "far")
                
        inputs = self.processor(
            text=in_prompt,
            return_tensors="pt",
            padding="longest",
            truncation=True
        ).to(self.device)
        
        return inputs

    def generate_embeddings(self, in_data, in_true, in_data_mark):
        prompt1 = {
            'train': "From [t1] to [t2], th values were [x1, ..., xn]. They were sampled every hour, The total trend was [trends].",
            'val': "From [t1] to [t2], th values were [x1, ..., xn]. They were sampled every hour, The total trend was [trends].",
            'test': "From [t1] to [t2], th values were [x1, ..., xn]. They were sampled every hour, The total trend was [trends]."
            }
        
        prompt2 = {
            'train': "[Sensor values]: [x1, ..., xn]; [Time period]: From [t1] to [t2]; [Sampling frequency]: sampled every hour; [Total trend]: [trends]; [Reference values]: [y1, ..., yn].",
            'val': "[Sensor values]: [x1, ..., xn]; [Time period]: From [t1] to [t2]; [Sampling frequency]: sampled every hour; [Total trend]: [trends].",
            'test': "[Sensor values]: [x1, ..., xn]; [Time period]: From [t1] to [t2]; [Sampling frequency]: sampled every hour; [Total trend]: [trends].",
        }
        
        prompt3 = {
            'train': "[Sensor values]: [x1, ..., xn]; [Time period]: From [t1] to [t2]; [Sampling frequency]: sampled every hour; [Total trend]: [trends]; [Expected PM2.5 level]: <expected level>.",
            'val': "[Sensor values]: [x1, ..., xn]; [Time period]: From [t1] to [t2]; [Sampling frequency]: sampled every hour; [Total trend]: [trends]; [Expected PM2.5 level]: <expected level>.",
            'test': "[Sensor values]: [x1, ..., xn]; [Time period]: From [t1] to [t2]; [Sampling frequency]: sampled every hour; [Total trend]: [trends]; [Expected PM2.5 level]: <expected level>.",
        }
        
        prompt4 = {
            'train': "[Sensor values]: [x1, ..., xn]; [Time period]: From [t1] to [t2]; [Sampling frequency]: sampled every hour; [Total trend]: [trends]; [Hurst exponent]: [H]; [Expected PM2.5 level]: <expected level>.",
            'val': "[Sensor values]: [x1, ..., xn]; [Time period]: From [t1] to [t2]; [Sampling frequency]: sampled every hour; [Total trend]: [trends]; [Hurst exponent]: [H]; [Expected PM2.5 level]: <expected level>.",
            'test': "[Sensor values]: [x1, ..., xn]; [Time period]: From [t1] to [t2]; [Sampling frequency]: sampled every hour; [Total trend]: [trends]; [Hurst exponent]: [H]; [Expected PM2.5 level]: <expected level>.",
        }
        
        prompt5 = {
            'train': "[Sensor values]: [x1, ..., xn]; [Time period]: From [t1] to [t2]; [Sampling frequency]: sampled every hour; [Total trend]: [trends]; [Hurst exponent]: The series exhibits <persistent/mean-reverting/random> behavior; [Expected PM2.5 level]: The expected PM2.5 concentration is <expected level> since the distance from the measuring site to the main road is [qdis].",
            'val': "[Sensor values]: [x1, ..., xn]; [Time period]: From [t1] to [t2]; [Sampling frequency]: sampled every hour; [Total trend]: [trends]; [Hurst exponent]: The series exhibits <persistent/mean-reverting/random> behavior; [Expected PM2.5 level]: The expected PM2.5 concentration is <expected level> since the distance from the measuring site to the main road is [qdis].",
            'test': "[Sensor values]: [x1, ..., xn]; [Time period]: From [t1] to [t2]; [Sampling frequency]: sampled every hour; [Total trend]: [trends]; [Hurst exponent]: The series exhibits <persistent/mean-reverting/random> behavior; [Expected PM2.5 level]: The expected PM2.5 concentration is <expected level> since the distance from the measuring site to the main road is [qdis].", 
        }
        
        prompt6 = {
            'train': "[Sensor values]: [x1, ..., xn]; [Total trend]: [trends]; [Hurst exponent]: The series exhibits <persistent/mean-reverting/random> behavior; [Expected PM2.5 level]: The expected PM2.5 concentration is <expected level> since the distance from the measuring site to the main road is [qdis].",
            'val': "[Sensor values]: [x1, ..., xn]; [Total trend]: [trends]; [Hurst exponent]: The series exhibits <persistent/mean-reverting/random> behavior; [Expected PM2.5 level]: The expected PM2.5 concentration is <expected level> since the distance from the measuring site to the main road is [qdis].",
            'test': "[Sensor values]: [x1, ..., xn]; [Total trend]: [trends]; [Hurst exponent]: The series exhibits <persistent/mean-reverting/random> behavior; [Expected PM2.5 level]: The expected PM2.5 concentration is <expected level> since the distance from the measuring site to the main road is [qdis].", 
        }
        
        prompt_list = [prompt1, prompt2, prompt3, prompt4, prompt5, prompt6] 
        input_template = prompt_list[self.prompt_type - 1][self.divide[0]]
        
        # 1. 生成所有prompt并计算最大长度
        tokenized_prompts = []
        max_token_count = 0
        for i in range(len(in_data)):
            for j in range(in_data.shape[2]):
                inputs = self._prepare_prompt(input_template, in_data, in_true, in_data_mark, i, j)
                tokenized_prompt = inputs['input_ids'].to(self.device)
                # 更新最大长度
                current_len = tokenized_prompt.shape[1]
                max_token_count = max(max_token_count, current_len)
                tokenized_prompts.append((i, inputs, j))

        in_prompt_emb = torch.zeros(
            (len(in_data), max_token_count, self.d_model, in_data.shape[2]),
            dtype=torch.float16,
            device=self.device
        )

        # 3. 生成嵌入并在嵌入层面进行填充
        for i, inputs, j in tokenized_prompts:
            with torch.no_grad():
                prompt_embeddings = self.model(**inputs.to(self.device)).last_hidden_state
                
            padding_length = max_token_count - inputs['input_ids'].to(self.device).shape[1]

            if padding_length > 0:
                last_token_embedding = prompt_embeddings[:, -1, :].unsqueeze(1)  #[1, 1, d_model]
                padding = last_token_embedding.repeat(1, padding_length, 1)  #[1, padding_length, d_model]
                prompt_embeddings_padded = torch.cat([prompt_embeddings, padding],
                                                     dim=1)  #[1, max_token_count, d_model]
            else:
                prompt_embeddings_padded = prompt_embeddings

            in_prompt_emb[i, :max_token_count, :, j] = prompt_embeddings_padded

            last_token_emb = in_prompt_emb[:, max_token_count - 1:max_token_count, :, :]
            last_token_emb = last_token_emb.squeeze(1)

            torch.cuda.empty_cache()

        return last_token_emb
