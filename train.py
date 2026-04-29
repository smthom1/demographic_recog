import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from dataset import FairFaceDataset
from initial import FaceDemographicsNet

def train_model(epochs=10, batch_size=32, learning_rate=1e-3):
    # 1. Hardware device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 2. Data transforms (Model expects 128x128 images based on our earlier config)
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 3. Create Datasets and DataLoaders
    # Note: img_dir is set to '.' because the CSV paths like 'train/1.jpg' 
    # will resolve to './train/1.jpg'
    train_dataset = FairFaceDataset(csv_file='fairface_label_train.csv', img_dir='.', transform=transform)
    val_dataset = FairFaceDataset(csv_file='fairface_label_val.csv', img_dir='.', transform=transform)

    # Windows PyTorch can have issues with num_workers > 0 without entry point protections, 
    # but we are in __main__. We set to 0 just to ensure safe local runtime out-of-the-box.
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    # 4. Model Setup
    # 7 race classes as defined in our mapping
    model = FaceDemographicsNet(num_race_classes=7).to(device)

    # 5. Define Optimizers and Losses
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Age is a continuous value, so MSE (Mean Squared Error)
    criterion_age = nn.MSELoss()
    # Race is categorical, CrossEntropyLoss handles that
    criterion_race = nn.CrossEntropyLoss()
    # Gender is binary, mapped as 0/1 integers, so CrossEntropyLoss is fine for a 2-class output 
    criterion_gender = nn.CrossEntropyLoss()

    print("Starting Training...")
    
    # 6. Training Loop
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        # tqdm for progress bar
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        
        for images, ages, races, genders in pbar:
            images = images.to(device)
            # Ensure ages has the right dimension (batch_size, 1) for MSE loss
            ages = ages.to(device).unsqueeze(1) 
            races = races.to(device)
            genders = genders.to(device)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass
            out_age, out_race, out_gender = model(images)
            
            # Compute losses
            loss_age = criterion_age(out_age, ages)
            loss_race = criterion_race(out_race, races)
            loss_gender = criterion_gender(out_gender, genders)
            
            # Combine losses
            # Note: We add a small weight scale (0.1) to max sure the MSE Age loss 
            # doesn't completely eclipse the categorical CrossEntropy losses.
            total_loss = (loss_age * 0.1) + loss_race + loss_gender
            
            # Backpropagation
            total_loss.backward()
            optimizer.step()
            
            running_loss += total_loss.item()
            pbar.set_postfix({'loss': running_loss/len(pbar)})
            
        # Validation Phase
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            pbar_val = tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]")
            for images, ages, races, genders in pbar_val:
                images = images.to(device)
                ages = ages.to(device).unsqueeze(1)
                races = races.to(device)
                genders = genders.to(device)

                out_age, out_race, out_gender = model(images)
                
                loss_age = criterion_age(out_age, ages)
                loss_race = criterion_race(out_race, races)
                loss_gender = criterion_gender(out_gender, genders)
                
                total_val_loss = (loss_age * 0.1) + loss_race + loss_gender
                val_loss += total_val_loss.item()
                
                pbar_val.set_postfix({'val_loss': val_loss/len(pbar_val)})
                
        # Save model checkpoint
        torch.save(model.state_dict(), f'model_epoch_{epoch+1}.pth')
        print(f"Epoch {epoch+1} Summary - Train Loss: {running_loss/len(train_loader):.4f}, Val Loss: {val_loss/len(val_loader):.4f}")

if __name__ == '__main__':
    # You can tweak batch size based on your GPU VRAM, 32 is a safe start
    train_model(epochs=10, batch_size=32, learning_rate=1e-3)
