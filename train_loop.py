import torch
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
import os
import torch.optim as optim

class Trainer:
    def __init__(self, model, train_loader, val_loader, loss_fn, optimizer, device="cuda"):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.device = device
        self.scaler = GradScaler()
        self.best_dice = 0.0
        
    def train_epoch(self, epoch):
        self.model.train()
        epoch_loss = 0
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} [Train]")
        
        for batch in pbar:
            images = batch['image'].to(self.device)
            labels = batch['label'].to(self.device)
            missing_mask = batch['missing_mask'].to(self.device)
            
            self.optimizer.zero_grad()
            
            with autocast():
                # Forward pass
                outputs = self.model(images, missing_mask=missing_mask)
                loss = self.loss_fn(outputs, labels)
                
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            epoch_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
            
        return epoch_loss / len(self.train_loader)

    def validate_epoch(self, epoch):
        self.model.eval()
        epoch_loss = 0
        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch} [Val]")
        
        # Simple validation: Just loss for now. 
        # Full metrics (Dice per class) should be added here or in inference.
        
        with torch.no_grad():
            for batch in pbar:
                images = batch['image'].to(self.device)
                labels = batch['label'].to(self.device)
                missing_mask = batch['missing_mask'].to(self.device)
                
                with autocast():
                    outputs = self.model(images, missing_mask=missing_mask)
                    loss = self.loss_fn(outputs, labels)
                
                epoch_loss += loss.item()
                pbar.set_postfix({'val_loss': loss.item()})
                
        return epoch_loss / len(self.val_loader)

    def fit(self, epochs, save_dir="checkpoints"):
        os.makedirs(save_dir, exist_ok=True)
        
        for epoch in range(1, epochs + 1):
            train_loss = self.train_epoch(epoch)
            val_loss = self.validate_epoch(epoch)
            
            print(f"Epoch {epoch}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}")
            
            # Save periodic
            if epoch % 10 == 0:
                torch.save(self.model.state_dict(), f"{save_dir}/model_epoch_{epoch}.pth")
                
            # Define 'best' logic (e.g. lowest loss or highest Dice)
            # For now just save last
            torch.save(self.model.state_dict(), f"{save_dir}/last_model.pth")
