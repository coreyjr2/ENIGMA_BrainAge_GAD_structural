#!/usr/bin/env python3
# -*- coding: utf-8 -*-

'''This is a script for deploying a CNN model for predicting brain age.'''

##################################
#### Load in relevant modules ####
##################################

# general
import os
import numpy as np
import datetime
from datetime import date
from tqdm import tqdm
import sys
# import sys
import uuid
import argparse

import pandas as pd

# sklearn
from sklearn.model_selection import train_test_split
# pytorch

import torch
import torch.nn as nn
import torch.nn.utils as utils
from torch.utils.data import TensorDataset, DataLoader
import torch.nn.functional as F
from torch.optim.lr_scheduler import StepLR
from torchvision import transforms

from tensorboardX import SummaryWriter

# load the model from the other script
sys.path.append('/path/to/project/CNN_Models/')
from PyTorch_CNN_model import Brain3DCNN

# from medcam import medcam

###############################
#### Set initial variables ####
###############################

script_start = datetime.datetime.now()
run_id = str(uuid.uuid4())[:8]
today = date.today()
today = str(today.strftime("%Y-%m-%d"))

# Create the argument parser
parser = argparse.ArgumentParser(description='This is a script for deploying a CNN model for predicting brain age. This version is designed to run on GPUs.')

# Add the command-line arguments
parser.add_argument('--data_source',default='Full', type=str, help='Which subset of the data to use')
parser.add_argument('--data_normalized', type=bool, default=False, help='Whether to normalize the data')
parser.add_argument('--data_augmented', type=bool, default=False, help='Whether to augment the data')
parser.add_argument('--data_shuffled', type=bool, default=True, help='Whether to shuffle the data')
parser.add_argument('--max_grad_norm', type=float, default = 1.0, help='Value for max gradient norm')
parser.add_argument('--num_epochs', type=int,default=2, help='Number of epochs')
parser.add_argument('--lr', type=float, default=.0001, help='Learning rate')
parser.add_argument('--batch_size', type=int,default=256, help='Batch size')
parser.add_argument('--optimizer_name',default='Adam', type=str, help='Name of the optimizer')
parser.add_argument('--schedule', type=bool, default=False, help='Whether to use LR scheduler')
parser.add_argument('--seed', type=int, default=None, help='Seed')
parser.add_argument('--num_models', type=int,default=2, help='Number of models in the ensemble')

# Parse the command-line arguments
args = parser.parse_args()

# Access the variable values
data_source = args.data_source
data_normalized = args.data_normalized
data_augmented = args.data_augmented
data_shuffled = args.data_shuffled
max_grad_norm = args.max_grad_norm
num_epochs = args.num_epochs
lr = args.lr
batch_size = args.batch_size
optimizer_name = args.optimizer_name
schedule = args.schedule
num_models = args.num_models

# Set the model name
model_name =f'PyTorch_CNN_gpu_{data_source}_{run_id}'

# Disable the inbuilt cudnn auto-tuner that finds the best algorithm to use for your hardware.
torch.backends.cudnn.benchmark = False
# Certain operations in Cudnn are not deterministic, and this line will force them to behave!
torch.backends.cudnn.deterministic = True

#For summarizing
log_directory = '/path/to/project/logs'
writer = SummaryWriter(log_dir = log_directory)


##########################
#### Define functions ####
##########################

def split_batch(batch, device_ids):
    batch_size = batch.size(0)
    chunk_size = (batch_size + len(device_ids) - 1) // len(device_ids)  # Ceiling division
    chunks = [batch[i * chunk_size : (i + 1) * chunk_size] for i in range(len(device_ids))]
    return chunks

###################
### Set up GPUs ###
###################

#Empty GPU cahce just in case
torch.cuda.empty_cache()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.cuda.is_available():
    device_count = torch.cuda.device_count()    
    print(f"Using {device_count} GPU(s) for training.")
    
else:
    print('Using CPU.')
    
device_list = [0,1,2,3]
####################
### Load in data ###
####################

# Set directories
data_dir_images = '/path/to/project/BIDS/'
data_dir_cov = '/path/to/project/lists/covariates/'
data_path = '/path/to/project/code/data/'

print("Loading in Data...", flush=True)
# Set directories
data_dir = '/path/to/project/code/CNN_Models/test_data/'
data_dir_images = '/path/to/project/BIDS/'
# load in data

train_covariates = pd.read_excel(f'{data_path}/hc_covariates.xlsx')
test_covariates = pd.read_excel(f'{data_path}/dx_covariates.xlsx')

train_data = np.load('/path/to/project/lists/derivatives/train_array_fp32.npy')
train_data = np.transpose(train_data, (0, 4, 1, 2, 3))

if data_source == 'Under25':
    print("Selecting only subects under 25...")
    

    # Apply the same filtering to the NumPy array
    train_data = train_data[train_covariates['Age'] < 25]
    
    # Filter the DataFrame based on the condition "Age" < 25
    train_covariates = train_covariates[train_covariates['Age'] < 25]


# Make our data for the model
X_train = train_data
y_train = train_covariates['Age']

if data_normalized == True:  
    print ('Train images mean before Z-scoring:')
    print ('GM: ', np.mean(X_train[:, 0, :, :, :]))
    print ('WM: ', np.mean(X_train[:, 1, :, :, :]))
    print ('T1: ', np.mean(X_train[:, 2, :, :, :]))
    print ('Jac: ', np.mean(X_train[:, 3, :, :, :]))
    # Loop over each subject's images
    for img_type in range(X_train.shape[1]):
        for sub_idx in range(X_train.shape[0]):
            sub_img = X_train[sub_idx, img_type, :, :, :]
    
        # Calculate mean and standard deviation for the subject's images
            mean = np.mean(sub_img)
            std = np.std(sub_img)
    
            sub_img -= mean
            sub_img /= std
    print('After Z score norm:')
    print ('GM: ', np.mean(X_train[:, 0, :, :, :]))
    print ('WM: ', np.mean(X_train[:, 1, :, :, :]))
    print ('T1: ', np.mean(X_train[:, 2, :, :, :]))
    print ('Jac: ', np.mean(X_train[:, 3, :, :, :]))
    

input_shape = (batch_size, X_train.shape[1], X_train.shape[2], X_train.shape[3], X_train.shape[4]) 
model = Brain3DCNN(input_shape=input_shape, output_type='continuous')

# Calculate number of parameters
total_params = sum(p.numel() for p in model.parameters())
print(f"Total number of parameters: {total_params}", flush=True)

# Set model loss functions 
criterion = nn.L1Loss()  # For continuous output_type
mse_criterion = nn.MSELoss()
criterion = criterion.to(device)
mse_criterion = mse_criterion.to(device)

if optimizer_name == 'Adam':    
    optimizer = torch.optim.Adam(model.parameters(), lr)
if schedule == True:
    scheduler = StepLR(optimizer, step_size=10, gamma=0.00001)

if schedule == True:
    sched_name = scheduler.__class__.__name__
else:
    sched_name = 'N/A'


#####################
### Run the model ###
#####################

print('Beginning training...', flush=True)

# List to store trained models
trained_models = []
train_mae_list = []
train_mse_list = []
val_mae_list = []
val_mse_list = []

# Train N different models
for model_index in range(num_models):
    # Set different random seed or modify architecture/hyperparameters for each model
    # torch.manual_seed(model_index + 1)  # Example: Set a different random seed for each model  
    print('- - - - - - - - -', flush=True)
    print(f'Training model {model_index + 1}', flush=True)
    print('- - - - - - - - -', flush=True)
    
    
    X_train, X_valid, y_train, y_valid = train_test_split(train_data, train_covariates['Age'], train_size=.9, shuffle=True) 
    
    # Make the data into tensors
    X_train = torch.Tensor(X_train)
    X_valid = torch.Tensor(X_valid)
    y_train = torch.Tensor(np.array(y_train.to_frame()))
    y_valid = torch.Tensor(np.array(y_valid.to_frame()))
    
    # use pytorch dataloaders
    train_dataset = TensorDataset(X_train, y_train)
    
    
    if data_augmented == True:
        print('Augmenting data...', flush=True)
        
        # Define transformations    
        augmentation_transforms = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(degrees=30),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=(-20, 20))
        ])
        
        augmented_dataset = []
        for images, labels in train_dataset:
            augmented_images = torch.zeros_like(images)
            for sub in range(images.shape[0]):
                augmented_images[sub] = augmentation_transforms(images[sub])
            augmented_dataset.append((augmented_images, labels))
        
        combined_dataset = train_dataset + augmented_dataset
        train_loader = DataLoader(combined_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
        
        print('Data augmentation finished.', flush=True)
    
    else:    
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
      
    
    valid_dataset = TensorDataset(X_valid, y_valid)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, num_workers=2, pin_memory=True, drop_last=True)
              
        
    # Initialize the model and optimizer
    model = Brain3DCNN(input_shape=input_shape, output_type='continuous')
    model = model.to(device)
    model.train()  # Set the model to training mode
    if optimizer_name == 'Adam':    
        optimizer = torch.optim.Adam(model.parameters(), lr)
    if schedule == True:
        scheduler = StepLR(optimizer, step_size=10, gamma=0.00001)
        sched_name = 'Step'
    else:
        sched_name = None
    for epoch in range(num_epochs):
        total_loss = 0.0
        total_mse = 0.0
        
        # Training phase
        epoch_start = datetime.datetime.now()
        progress_bar = tqdm(train_loader, desc=f"[Epoch {epoch+1}/{num_epochs}] Training Model {model_index+1}...", leave=False)
        model.train()
        model_parameters = list(model.parameters())
        for param in model_parameters:
            param.data = param.data.to(device)
    
        for batch_idx, (batch_inputs, batch_labels) in enumerate(progress_bar):
            optimizer.zero_grad()  # Clear gradients
            batch_inputs = split_batch(batch_inputs, device_list)
            batch_labels = split_batch(batch_labels, device_list)
            
            # Compute outputs for each device
            device_losses = []
            device_mse = []
            # loop through the GPU's and caluclate outputs
            for i, device in enumerate(device_list):         
                inputs = batch_inputs[i].to(device)
                labels = batch_labels[i].to(device)
                
                # send model parameters to the GPU               
                model.to(device)
                model_parameters = list(model.parameters())
                for param in model_parameters:
                    param.data = param.data.to(device)
                
                # For each device, caluclate outputs and error
                outputs = model(inputs)
                outputs = outputs.to(device)
                loss = criterion(outputs, labels)
                device_losses.append(loss.item() * inputs.size(0))
                mse = F.mse_loss(outputs, labels)
                device_mse.append(mse.item() * inputs.size(0))
            
            # Aggregate the losses from all devices
            device_loss = sum(device_losses)
            total_loss += device_loss
            device_mse = sum(device_mse)
            total_mse += device_mse        
            #total SSE 
            
            # Backward pass
            loss.backward()
    
            # test to delete unneeded things?
            del batch_inputs, batch_labels, device_losses, device_mse, inputs, labels, outputs   
    
            # Clip gradients to the specified maximum norm
            utils.clip_grad_norm_(model.parameters(), max_grad_norm)        
            # Update the model parameters
            optimizer.step()
            # Learning rate scheduler
            if schedule == True:
                scheduler.step()
            # Progress bar
            progress_bar.set_postfix({"Loss": loss.item(), "MSE": mse.item()})
        
        train_avg_loss = total_loss / len(train_dataset)
        train_avg_mse = total_mse / len(train_dataset)        
        epoch_end = datetime.datetime.now() - epoch_start
        
        # Validation phase for the ensemble
        model.eval()  # Set the model to evaluation mode
        
        # List to store predictions from each model in the ensemble
        model_predictions = []
        
        with torch.no_grad():
            validation_loss = 0.0
            validation_mse = 0.0
            num_samples = 0
            
            for val_batch_inputs, val_batch_labels in valid_loader: 
                val_batch_inputs = val_batch_inputs.to(device)
                val_batch_labels = val_batch_labels.to(device)
                val_outputs = model(val_batch_inputs)
                val_loss = criterion(val_outputs, val_batch_labels)
                validation_loss += val_loss.item() * val_batch_inputs.size(0)
                val_mse = F.mse_loss(val_outputs, val_batch_labels)
                validation_mse += val_mse.item() * val_batch_inputs.size(0)
                num_samples += val_batch_inputs.size(0)
                
            # Calculate the average validation loss and MSE for the current model
            validation_avg_loss = validation_loss / num_samples
            validation_avg_mse = validation_mse / num_samples
            
            # Print the results for the current model and epoch
            print(f'[Model {model_index+1} - Epoch {epoch+1}/{num_epochs}] Train MAE: {train_avg_loss:.4f}, Train MSE: {train_avg_mse:.4f} || Val MAE: {validation_avg_loss:.4f}, Val MSE: {validation_avg_mse:.4f} || Epoch time: {epoch_end.total_seconds():.1f} seconds', flush=True)
            
            # Save the predictions of the current model for aggregation later
            model_predictions.append(val_outputs)
    
             
    # Add the trained model to the list
    trained_models.append(model)
    
    # Aggregate the predictions from all models in the ensemble
    # ensemble_predictions = torch.stack(model_predictions)
    # final_ensemble_prediction = torch.mean(ensemble_predictions, dim=0)  # You can use mean for regression tasks
    
    # # Calculate metrics for the ensemble prediction
    # final_val_loss = criterion(final_ensemble_prediction, val_batch_labels).item()
    # final_val_mse = F.mse_loss(final_ensemble_prediction, val_batch_labels).item()
            
    # Summary metrics for the models
    train_mae_list.append(train_avg_loss)
    train_mse_list.append(train_avg_mse)
    val_mae_list.append(validation_avg_loss)
    val_mse_list.append(validation_avg_mse)  

ensemble_train_mae = np.mean(train_mae_list)
ensemble_train_mse = np.mean(train_mse_list)
ensemble_val_mae = np.mean(val_mae_list)
ensemble_val_mse = np.mean(val_mse_list)


# Print the results for the ensemble (you can also add test phase here)
print('- - - - - - - - - - - - - - - - - - - - - - - -', flush=True)
print('Model training finished!', flush=True)
end_time = datetime.datetime.now()
training_time = end_time - script_start
print(f"Total time to train models: {training_time}", flush=True)
print('- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -', flush=True)
print(f'Ensemble Final - Train MAE: {ensemble_train_mae:.4f}, Train MSE: {ensemble_train_mse:.4f} || Val MAE: {ensemble_val_mae:.4f}, Val MSE: {ensemble_val_mse:.4f} ', flush=True)
print('- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -', flush=True)


# Store the results of each model's individual train and validation metrics
train_result_df = pd.DataFrame({'train_mae': train_mae_list,
                                'train_mse': train_mse_list,
                                'val_mae': val_mae_list,
                                'val_mse': val_mse_list})
               
# Save the DataFrame to a file (e.g., CSV)
train_result_df.to_csv(f'/path/to/project/lists/derivatives/model_performance/train_performance_{run_id}.csv' , index=False)


# Clear some space after
model = model.to(torch.device('cpu'))
torch.cuda.empty_cache()

# save the model
for i, model in enumerate(trained_models):
    torch.save(model.state_dict(), f'/path/to/project/lists/derivatives/models/{model_name}_{i}_model.pth')

print('Models saved.', flush=True)

del X_train, y_train
print('Beginning model testing...', flush=True)

command = f"/path/to/project/code/CNN_Models/PyTorch_CNN_gpu_ensemble_testing.py {model_name} {today} {data_source} {data_normalized} {data_augmented} {max_grad_norm} {num_epochs} {lr} {batch_size} {optimizer_name} {sched_name} {ensemble_train_mse} {ensemble_train_mae} {ensemble_val_mae} {ensemble_val_mse} {run_id} {num_models} {training_time}"
exit_code = os.system(command)

