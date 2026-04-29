import torch
import torch.nn as nn

class FaceDemographicsNet(nn.Module):
    def __init__(self, num_race_classes):
        super(FaceDemographicsNet, self).__init__()
        
        # Shared CNN layers
        self.shared_features = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Assuming 128x128 input image
        self.flattened_size = 128 * 16 * 16 
        
        # Age Head
        self.age_head = nn.Sequential(
            nn.Linear(self.flattened_size, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 1) 
        )
        
        # Race Head
        self.race_head = nn.Sequential(
            nn.Linear(self.flattened_size, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_race_classes) 
        )
        
        # Gender Head
        self.gender_head = nn.Sequential(
            nn.Linear(self.flattened_size, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 2) # Male (0), Female (1)
        )

    def forward(self, x):
        # Extract features
        x = self.shared_features(x)
        x = x.view(x.size(0), -1) 
        
        # Pass features to heads
        predicted_age = self.age_head(x)
        predicted_race = self.race_head(x)
        predicted_gender = self.gender_head(x)
        
        return predicted_age, predicted_race, predicted_gender