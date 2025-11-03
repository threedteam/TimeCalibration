import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
from torch.utils.data import DataLoader, TensorDataset
import random

class VGGPredictionSelector:
    def __init__(self, input_channels=1, dropout=0.5, learning_rate=0.001, epochs=100, batch_size=32, random_state=2025):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.dropout = dropout
        self.scaler = StandardScaler()
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.input_channels = input_channels

        self._set_seed(random_state)

    def _set_seed(self, seed):
        self.random_state = seed
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def padding_input(self, pred_values):
        if len(pred_values) == 0:
            return None

        if len(pred_values) < self.max_pred_count:
            padded_preds = np.pad(pred_values,
                                  (0, self.max_pred_count - len(pred_values)),
                                  mode='mean')
            return padded_preds
        else:
            return pred_values

    def prepare_training_data(self, time_to_preds, time_to_real):
        X_train = []
        y_train = []

        max_count = max(len(preds) for preds in time_to_preds.values())
        self.max_pred_count = max_count

        for timestamp, pred_values in time_to_preds.items():
            if timestamp not in time_to_real or len(pred_values) == 0:
                continue

            padded_preds = self.padding_input(pred_values)
            X_train.append(padded_preds)
            y_train.append(time_to_real[timestamp])

        return np.array(X_train), np.array(y_train)

    class VGG16Model(nn.Module):
        def __init__(self, input_size, in_channels=1, dropout=0.5):
            super(VGGPredictionSelector.VGG16Model, self).__init__()

            self.conv_layers = nn.Sequential(
                # Block 1
                nn.Conv1d(in_channels, 64, kernel_size=3, padding=1),
                nn.BatchNorm1d(64),
                nn.ReLU(inplace=True),
                nn.Conv1d(64, 64, kernel_size=3, padding=1),
                nn.BatchNorm1d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(kernel_size=2, stride=2),

                # Block 2
                nn.Conv1d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm1d(128),
                nn.ReLU(inplace=True),
                nn.Conv1d(128, 128, kernel_size=3, padding=1),
                nn.BatchNorm1d(128),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(kernel_size=2, stride=2), # 6

                # Block 3
                nn.Conv1d(128, 256, kernel_size=3, padding=1),
                nn.BatchNorm1d(256),
                nn.ReLU(inplace=True),
                nn.Conv1d(256, 256, kernel_size=3, padding=1),
                nn.BatchNorm1d(256),
                nn.ReLU(inplace=True),
                nn.Conv1d(256, 256, kernel_size=3, padding=1),
                nn.BatchNorm1d(256),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(kernel_size=2, stride=2), # 3

                # Block 4
                nn.Conv1d(256, 512, kernel_size=3, padding=1),
                nn.BatchNorm1d(512),
                nn.ReLU(inplace=True),
                nn.Conv1d(512, 512, kernel_size=3, padding=1),
                nn.BatchNorm1d(512),
                nn.ReLU(inplace=True),
                nn.Conv1d(512, 512, kernel_size=3, padding=1),
                nn.BatchNorm1d(512),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(kernel_size=2, stride=2), # 1

                # Block 5
                nn.Conv1d(512, 512, kernel_size=3, padding=1),
                nn.BatchNorm1d(512),
                nn.ReLU(inplace=True),
                nn.Conv1d(512, 512, kernel_size=3, padding=1),
                nn.BatchNorm1d(512),
                nn.ReLU(inplace=True),
                nn.Conv1d(512, 512, kernel_size=3, padding=1),
                nn.BatchNorm1d(512),
                nn.ReLU(inplace=True),
            )

            self.classifier = nn.Sequential(
                nn.Linear(512 * 1, 4096),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(4096, 4096),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(4096, 1)
            )

        def forward(self, x):
            x = x.unsqueeze(1)
            x = self.conv_layers(x)
            x = x.view(x.size(0), -1)  # 展平
            x = self.classifier(x)
            return x.squeeze()

    def _calculate_validation_loss(self, val_dataloader, criterion):
        """计算验证集损失"""
        self.model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch_X, batch_y in val_dataloader:
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item()

        return val_loss / len(val_dataloader)

    def train(self, time_to_preds, time_to_real, time_val_preds, time_val_real):
        X, y = self.prepare_training_data(time_to_preds, time_to_real)
        X_val, y_val = self.prepare_training_data(time_val_preds, time_val_real)

        if len(X) == 0:
            raise ValueError("No enough training data.")

        X_scaled = self.scaler.fit_transform(X)
        X_val_scaled = self.scaler.transform(X_val)

        X_tensor = torch.FloatTensor(X_scaled).to(self.device)
        y_tensor = torch.FloatTensor(y).to(self.device)
        X_val_tensor = torch.FloatTensor(X_val_scaled).to(self.device)
        y_val_tensor = torch.FloatTensor(y_val).to(self.device)

        dataset = TensorDataset(X_tensor, y_tensor)
        val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        val_dataloader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)

        self.model = self.VGG16Model(X.shape[1], self.input_channels, self.dropout).to(self.device)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=0.0001)

        self.model.train()
        best_loss = float('inf')
        best_model_state = None
        patience = 10
        patience_counter = 0
        idx = 0

        train_losses = []
        val_losses = []

        for epoch in range(self.epochs):
            epoch_loss = 0
            for batch_X, batch_y in dataloader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            avg_epoch_loss = epoch_loss / len(dataloader)
            train_losses.append(avg_epoch_loss)

            avg_val_loss = self._calculate_validation_loss(val_dataloader, criterion)
            val_losses.append(avg_val_loss)

            if avg_val_loss < best_loss:
                best_loss = avg_val_loss
                idx = epoch
                best_model_state = self.model.state_dict().copy()
                patience_counter = 0
            else:
                patience_counter += 1

            self.model.train()

            if (epoch + 1) % 10 == 0:
                print(f'Epoch [{epoch + 1}/{self.epochs}], Loss: {avg_epoch_loss:.4f}, Val Loss: {avg_val_loss:.4f}')

            if patience_counter >= patience:
                print(f'Early stopping at epoch {epoch + 1}')
                break


        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
            print(f'Best model restored with loss: {best_loss:.4f}')
            print(f'Best epoch: {idx}')

        self.model.eval()
        with torch.no_grad():
            y_pred = self.model(X_tensor).cpu().numpy()
            train_mae = mean_absolute_error(y, y_pred)
            print(f"训练完成，训练集MAE: {train_mae:.4f}，最佳验证损失: {best_loss:.4f}")

        return self

    def predict_best(self, pred_values):
        if self.model is None:
            raise ValueError("Training model first.")

        if len(pred_values) == 0:
            return 0
        elif len(pred_values) == 1:
            return pred_values[0]

        X_input = self.padding_input(pred_values)
        if X_input is None:
            return np.mean(pred_values)

        X_scaled = self.scaler.transform([X_input])
        X_tensor = torch.FloatTensor(X_scaled).to(self.device)

        self.model.eval()
        with torch.no_grad():
            prediction = self.model(X_tensor).cpu().numpy()
            return prediction

    def apply_to_dataset(self, time_to_preds):
        selected_predictions = []

        for timestamp, pred_values in time_to_preds.items():
            if len(pred_values) == 0:
                continue

            best_pred = self.predict_best(pred_values)
            selected_predictions.append(best_pred)

        return selected_predictions