import torch
from torch import optim
import torch.nn as nn
import numpy as np
import os
import random
from torch.utils.data import DataLoader
from data_provider.data_loader_emb import Dataset_Monica
from models.TimeCMA import Dual
import faulthandler


faulthandler.enable()
torch.cuda.empty_cache()
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:150"


class trainer:
    def __init__(self, channel, num_nodes, seq_len, pre_len, dropout_n, d_llm, e_layer, d_layer, head, lrate, wdecay, device, epochs):
        self.model = Dual(
            device=device, channel=channel, num_nodes=num_nodes, seq_len=seq_len, pre_len=pre_len,
            dropout_n=dropout_n, d_llm=d_llm, e_layer=e_layer, d_layer=d_layer, head=head
        )
        
        self.optimizer = optim.AdamW(self.model.parameters(), lr=lrate, weight_decay=wdecay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=min(epochs, 50), eta_min=1e-6)
        self.loss = nn.MSELoss()
        self.MAE = nn.L1Loss()
        self.clip = 5


    def train(self, input, embeddings, real):
        self.model.train()
        self.optimizer.zero_grad()
        predict = self.model(input, embeddings)
        
        loss = self.loss(predict, real)
        loss.backward()
        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip) # type: ignore
        self.optimizer.step()
        mae = self.MAE(predict, real)
        return loss.item(), mae.item()
    
    
    def eval(self, input, embeddings, real_val):
        self.model.eval()
        with torch.no_grad():
            predict = self.model(input, embeddings)
        loss = self.loss(predict, real_val)
        mae = self.MAE(predict, real_val)
        return loss.item(), mae.item()


def load_data(args):
    train_set = Dataset_Monica(root_path=args.data_path, flag='train', seq_len=args.seq_len, pre_len=args.pre_len, prompt_type=args.prompt_type)
    val_set = Dataset_Monica(root_path=args.data_path, flag='val', seq_len=args.seq_len, pre_len=args.pre_len, prompt_type=args.prompt_type)
    test_set = Dataset_Monica(root_path=args.data_path, flag='test', seq_len=args.seq_len, pre_len=args.pre_len, prompt_type=args.prompt_type)
    
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=False, drop_last=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, drop_last=True, num_workers=args.num_workers)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=args.num_workers)

    return train_set, val_set, test_set, train_loader, val_loader, test_loader


def seed_it(seed):
    random.seed(seed)
    os.environ["PYTHONSEED"] = str(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.enabled = True
    torch.manual_seed(seed)
    

def main(args):
    seed_it(args.seed)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("Loading data...")
    train_set, val_set, test_set, train_loader, val_loader, test_loader = load_data(args)
    
    trainer_obj = trainer(
        channel=args.channel,
        num_nodes=args.num_nodes,
        seq_len=args.seq_len,
        pre_len=args.pre_len,
        dropout_n=args.dropout_n,
        d_llm=args.d_llm,
        e_layer=args.e_layer,
        d_layer=args.d_layer,
        head=args.head,
        lrate=args.learning_rate,
        wdecay=args.weight_decay,
        device=device,
        epochs=args.epochs
    )
    
    # training
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    patience_counter = 0
    
    print("Start training...")
    for epoch in range(args.epochs):
        train_loss_list = []
        train_mae_list = []
        
        for i, (batch_x, batch_y, batch_mark, y_mark, batch_embeddings) in enumerate(train_loader):
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)
            batch_mark = batch_mark.float().to(device)
            batch_embeddings = batch_embeddings.float().to(device)
            
            loss, mae = trainer_obj.train(batch_x, batch_embeddings, batch_y)
            train_loss_list.append(loss)
            train_mae_list.append(mae)
            
        print(f"Epoch: {epoch+1}, Train Loss: {loss:.4f}, Train MAE: {mae:.4f}")
        
        # validation
        val_loss_list = []
        val_mae_list = []
        
        for i, (batch_x, batch_y, batch_mark, y_mark, batch_embeddings) in enumerate(val_loader):
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)
            batch_mark = batch_mark.float().to(device)
            batch_embeddings = batch_embeddings.float().to(device)
            
            loss, mae = trainer_obj.eval(batch_x, batch_embeddings, batch_y)
            val_loss_list.append(loss)
            val_mae_list.append(mae)
        
        train_loss = np.mean(train_loss_list)
        train_mae = np.mean(train_mae_list)
        val_loss = np.mean(val_loss_list)
        val_mae = np.mean(val_mae_list)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        
        trainer_obj.scheduler.step()
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(trainer_obj.model.state_dict(), os.path.join(args.save_path, f'best_model_{args.prompt_type}.pth'))
        else:
            patience_counter += 1
            
        print(f"Epoch: {epoch+1}, Train Loss: {train_loss:.4f}, Train MAE: {train_mae:.4f}, "
              f"Val Loss: {val_loss:.4f}, Val MAE: {val_mae:.4f}, "
              f"LR: {trainer_obj.optimizer.param_groups[0]['lr']:.6f}")
        
        if patience_counter >= args.es_patience:
            print(f"Early stopping at epoch {epoch+1}")
            break
    
    
    print("Testing...")
    trainer_obj.model.load_state_dict(torch.load(os.path.join(args.save_path, f'best_model_{args.prompt_type}.pth')))
    
    test_loss_list = []
    test_mae_list = []
    test_outputs = []
    all_pred_timestamps = []
    
    for i, (batch_x, batch_y, batch_mark, y_mark, batch_embeddings) in enumerate(test_loader):
        batch_x = batch_x.float().to(device)
        batch_y = batch_y.float().to(device)
        batch_mark = batch_mark.float().to(device)
        batch_embeddings = batch_embeddings.float().to(device)
        
        with torch.no_grad():
            preds = trainer_obj.model(batch_x, batch_embeddings)
        test_outputs.append(preds)
        batch_timestamps = y_mark.cpu().numpy()
        all_pred_timestamps.append(batch_timestamps)
        
        loss, mae = trainer_obj.eval(batch_x, batch_embeddings, batch_y)
        test_loss_list.append(loss)
        test_mae_list.append(mae)
        
    test_loss = np.mean(test_loss_list)
    test_mae = np.mean(test_mae_list)
    
    print(f"Test Loss: {test_loss:.4f}, Test MAE: {test_mae:.4f}")
       
      
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=2024)
    parser.add_argument('--data_path', type=str, default='./dataset/input_data/')
    parser.add_argument('--channel', type=int, required=True)
    parser.add_argument('--num_nodes', type=int, required=True)
    parser.add_argument('--seq_len', type=int, required=True)
    parser.add_argument('--pre_len', type=int, required=True)
    parser.add_argument('--batch_size', type=int, required=True)
    parser.add_argument('--num_workers', type=int, default=1)
    parser.add_argument('--dropout_n', type=float, default=0.1)
    parser.add_argument('--d_llm', type=int, required=True)
    parser.add_argument('--e_layer', type=int, required=True)
    parser.add_argument('--d_layer', type=int, required=True)
    parser.add_argument('--head', type=int, default=8)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--es_patience', type=int, default=10)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--prompt_type', type=int, default=1)
    parser.add_argument('--save_path', type=str, default='./checkpoints/')
    
    args = parser.parse_args()
    main(args)        