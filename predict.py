import torch
from torchvision import transforms
from PIL import Image
import os

from initial import FaceDemographicsNet

def main():
    model_path = 'model_epoch_10.pth'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Model Setup
    print(f"Loading model from {model_path}...")
    model = FaceDemographicsNet(num_race_classes=7).to(device)
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
    except FileNotFoundError:
        print(f"Error: Model checkpoint '{model_path}' not found.")
        print("Please wait for training to finish or provide a valid path.")
        return
    model.eval()

    # Data transforms (must match training exactly)
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Mappings from dataset.py
    idx_to_race = {
        0: 'White', 1: 'Black', 2: 'Indian', 3: 'East Asian', 
        4: 'Southeast Asian', 5: 'Middle Eastern', 6: 'Latino_Hispanic'
    }
    idx_to_gender = {
        0: 'Male', 1: 'Female'
    }

    print("\n--- Demographic Prediction Inference ---")
    print("Type 'q' or 'quit' to exit.")

    while True:
        image_path = input("\nEnter the path to an image file: ").strip()
        
        # Remove quotes if dragged and dropped in some terminals
        if image_path.startswith('"') and image_path.endswith('"'):
            image_path = image_path[1:-1]
        elif image_path.startswith("'") and image_path.endswith("'"):
            image_path = image_path[1:-1]

        if image_path.lower() in ['q', 'quit', 'exit']:
            break

        if not os.path.exists(image_path):
            print(f"File not found: {image_path}")
            continue

        try:
            # Load and transform image
            image = Image.open(image_path).convert("RGB")
            image_tensor = transform(image).unsqueeze(0).to(device) # Add batch dimension

            # Run inference
            with torch.no_grad():
                out_age, out_race, out_gender = model(image_tensor)
                
                # Extract predictions
                pred_age = out_age.item()
                _, pred_race_idx = torch.max(out_race, 1)
                _, pred_gender_idx = torch.max(out_gender, 1)

                predicted_race_label = idx_to_race[pred_race_idx.item()]
                predicted_gender_label = idx_to_gender[pred_gender_idx.item()]

            # Print results
            print("\n" + "-"*30)
            print(f"Image: {os.path.basename(image_path)}")
            print(f"Predicted Age    : {pred_age:.1f} years old")
            print(f"Predicted Race   : {predicted_race_label}")
            print(f"Predicted Gender : {predicted_gender_label}")
            print("-"*30)

        except Exception as e:
            print(f"Error processing image: {e}")

if __name__ == '__main__':
    main()
