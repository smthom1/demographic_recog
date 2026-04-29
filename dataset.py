import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image

class FairFaceDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        # Load the CSV file containing the labels
        self.annotations = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform
        
        # 1. Map Race string labels to integers (0-6) for classification
        self.race_to_idx = {
            'White': 0, 'Black': 1, 'Indian': 2, 'East Asian': 3, 
            'Southeast Asian': 4, 'Middle Eastern': 5, 'Latino_Hispanic': 6
        }
        
        # 2. Map Age brackets to numerical midpoints for regression
        self.age_bracket_to_midpoint = {
            '0-2': 1.0, '3-9': 6.0, '10-19': 14.5, '20-29': 24.5,
            '30-39': 34.5, '40-49': 44.5, '50-59': 54.5, '60-69': 64.5,
            'more than 70': 75.0
        }
        
        # 3. Map Gender string labels to integers (0-1) for classification
        self.gender_to_idx = {
            'Male': 0, 'Female': 1
        }

    def __len__(self):
        # Tells PyTorch how many total images we have
        return len(self.annotations)

    def __getitem__(self, index):
        # This function runs every time the model asks for a single image
        
        # Get the filename from the first column of the CSV
        img_name = self.annotations.iloc[index, 0] 
        img_path = os.path.join(self.img_dir, img_name)
        
        # Load the image and ensure it's standard RGB
        image = Image.open(img_path).convert("RGB")
        
        # Apply visual transformations (like resizing or converting to tensors)
        if self.transform:
            image = self.transform(image)
            
        # Extract the text labels from the CSV
        age_bracket = self.annotations.iloc[index, 1] # 'age' column
        gender_text = self.annotations.iloc[index, 2] # 'gender' column
        race_text = self.annotations.iloc[index, 3]   # 'race' column
        
        # Convert the text labels to numbers using our mappings
        age = float(self.age_bracket_to_midpoint[age_bracket])
        gender = int(self.gender_to_idx[gender_text])
        race = int(self.race_to_idx[race_text])
        
        # Return the image, the age (as a float), the race (as a long integer), and the gender (as a long integer)
        return image, torch.tensor(age, dtype=torch.float32), torch.tensor(race, dtype=torch.long), torch.tensor(gender, dtype=torch.long)