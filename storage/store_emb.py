import torch
import os
import h5py
from torch.utils.data import DataLoader
from data_provider.data_loader_save import Dataset_Monica
from storage.gen_prompt_emb import GenPromptEmb


def save_embeddings(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_set = Dataset_Monica(root_path=args.root_path, flag='train', timeenc=0, seq_len=args.seq_len, pre_len=args.pre_len)
    test_set = Dataset_Monica(root_path=args.root_path, flag='test', timeenc=0, seq_len=args.seq_len, pre_len=args.pre_len)
    val_set = Dataset_Monica(root_path=args.root_path, flag='val', timeenc=0, seq_len=args.seq_len, pre_len=args.pre_len)

    data_loader = {
        'train': DataLoader(train_set, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=args.num_workers),
        'test': DataLoader(test_set, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=args.num_workers),
        'val': DataLoader(val_set, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=args.num_workers)
    }[args.divide]

    gen_prompt_emb = GenPromptEmb(
        device=device, # type: ignore
        input_len=args.seq_len,
        model_name=args.model_name,
        divide=args.divide,
        prompt_type=args.prompt_type
    ).to(device)

    save_path = f"./Embeddings/prompt{args.prompt_type}/{args.divide}/"
    os.makedirs(save_path, exist_ok=True)

    emb_time_path = f"./Results/emb_logs/"
    os.makedirs(emb_time_path, exist_ok=True)

    for i, (x, y, x_mark, y_mark) in enumerate(data_loader):
        with torch.no_grad():
            embeddings, gflops = gen_prompt_emb.generate_embeddings(x.to(device), y.to(device), x_mark.to(device))

            file_path = f"{save_path}{i}.h5"
            with h5py.File(file_path, 'w') as hf:
                hf.create_dataset('embeddings', data=embeddings.detach().cpu().numpy())


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, default='./dataset/input_data')
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--seq_len', type=int, default=24)
    parser.add_argument('--pre_len', type=int, default=24)
    parser.add_argument('--d_model', type=int, default=2048)
    parser.add_argument('--model_name', type=str, default='LLM/Qwen1.5-1.8B-Chat/')
    parser.add_argument('--divide', type=str, default='train')
    parser.add_argument('--prompt_type', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=1)
    
    args = parser.parse_args()
    save_embeddings(args)