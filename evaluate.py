import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from dataset import FairFaceDataset
from initial import FaceDemographicsNet

def evaluate_model(model_path='model_epoch_10.pth', batch_size=32):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Data transforms
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Dataset and DataLoader
    print("Loading validation dataset...")
    val_dataset = FairFaceDataset(csv_file='fairface_label_val.csv', img_dir='.', transform=transform)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    # Model Setup
    print(f"Loading model from {model_path}...")
    model = FaceDemographicsNet(num_race_classes=7).to(device)
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
    except FileNotFoundError:
        print(f"Error: Model checkpoint '{model_path}' not found. Please wait for training to finish or provide a valid path.")
        return
    model.eval()

    print("Starting Evaluation...")
    
    total_age_error = 0.0
    correct_race = 0
    correct_gender = 0
    total_samples = 0
    
    criterion_age = nn.L1Loss(reduction='sum') # MAE

    with torch.no_grad():
        pbar = tqdm(val_loader, desc="Evaluating")
        for images, ages, races, genders in pbar:
            images = images.to(device)
            ages = ages.to(device)
            races = races.to(device)
            genders = genders.to(device)

            out_age, out_race, out_gender = model(images)
            
            # Age: out_age is shape (batch_size, 1), ages is (batch_size)
            out_age = out_age.squeeze(1)
            total_age_error += criterion_age(out_age, ages).item()
            
            # Race: argmax
            _, pred_race = torch.max(out_race, 1)
            correct_race += (pred_race == races).sum().item()
            
            # Gender: argmax
            _, pred_gender = torch.max(out_gender, 1)
            correct_gender += (pred_gender == genders).sum().item()
            
            total_samples += images.size(0)

    # Calculate final metrics
    mae_age = total_age_error / total_samples
    acc_race = (correct_race / total_samples) * 100
    acc_gender = (correct_gender / total_samples) * 100

    print("\n" + "="*30)
    print("Evaluation Results")
    print("="*30)
    print(f"Total Validation Samples : {total_samples}")
    print(f"Age Mean Absolute Error  : {mae_age:.2f} years")
    print(f"Race Accuracy            : {acc_race:.2f}%")
    print(f"Gender Accuracy          : {acc_gender:.2f}%")
    print("="*30)

if __name__ == '__main__':
    evaluate_model()
