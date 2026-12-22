#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# general
import os
import numpy as np
from datetime import date
import datetime
from tqdm import tqdm
import sys
import argparse
import pandas as pd

# pytorch
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import torch.nn.functional as F

# load the model from the other script
sys.path.append('/path/to/project/')
from PyTorch_CNN_model import Brain3DCNN


###############################
#### Set initial variables ####
###############################

#Empty GPU cahce just in case
torch.cuda.empty_cache()

# Create the argument parser
parser = argparse.ArgumentParser(description='This is a script for testing a CNN model for predicting brain age. This version is designed to run on GPUs.')

# Import variables from training script
model_name = sys.argv[1]
print(model_name)
today = sys.argv[2] 
print(today)
data_source = sys.argv[3]
print(data_source)
data_normalized = sys.argv[4]
print(data_normalized)
data_augmented = sys.argv[5]
max_grad_norm = sys.argv[6]
num_epochs = sys.argv[7]
lr = sys.argv[8]
batch_size = sys.argv[9]
optimizer_name = sys.argv[10]
sched_name = sys.argv[11]
ensemble_train_mse = sys.argv[12]
ensemble_train_mae = sys.argv[13]
ensemble_val_mae = sys.argv[14]
ensemble_val_mse = sys.argv[15]

run_id = sys.argv[16]
print(run_id)
num_models = int(sys.argv[17])

training_time = sys.argv[18]
print(training_time)

###################
### Set up GPUs ###
###################

#Empty GPU cahce just in case
torch.cuda.empty_cache()

device_list = []
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.cuda.is_available():
    device_count = torch.cuda.device_count()
    print(f"Using {device_count} GPU(s) for testing.")
    
else:
    print('Using CPU for testing.')

# Disable the inbuilt cudnn auto-tuner that finds the best algorithm to use for your hardware.
torch.backends.cudnn.benchmark = False
# Certain operations in Cudnn are not deterministic, and this line will force them to behave!
torch.backends.cudnn.deterministic = True

##########################
#### Define functions ####
##########################

def split_batch(batch, device_ids):
    batch_size = batch.size(0)
    chunk_size = (batch_size + len(device_ids) - 1) // len(device_ids)  # Ceiling division
    chunks = [batch[i * chunk_size : (i + 1) * chunk_size] for i in range(len(device_ids))]
    return chunks

####################################
##### Load in the testing data #####
####################################

# Set directories
data_dir_images = '/path/to/images'
data_dir_cov = '/path/to/project/covariates/'
data_path = '/path/to/project/data/'

# Set directories
data_dir = '/path/to/project/test_data/'
# load in data
print('Loading testing data...')
test_batch_size = 1
test_covariates = pd.read_excel(f'{data_path}/dx_covariates.xlsx')
X_test = np.load('/path/to/project/test_array_fp32.npy')

if data_source == 'Under25':
    print("Selecting only subects under 25...")

    # Apply the same filtering to the NumPy array
    X_test = X_test[test_covariates['Age'] < 25]
    
    # Filter the DataFrame based on the condition "Age" < 25
    test_covariates = test_covariates[test_covariates['Age'] < 25]
    test_covariates.reset_index(drop=True, inplace=True)

X_test = np.transpose(X_test, (0, 4, 1, 2, 3))
y_test = test_covariates['Age']
y_test = np.array(y_test.to_frame())
X_test = torch.Tensor(X_test)
y_test = torch.Tensor(y_test)
input_shape = (batch_size, X_test.shape[1], X_test.shape[2], X_test.shape[3], X_test.shape[4])
test_dataset = TensorDataset(X_test, y_test)
del X_test, y_test

test_loader = DataLoader(test_dataset, batch_size=test_batch_size, pin_memory=False)
print('Testing data loaded.')

#######################
### Model Evalution ###
#######################

trained_models = []
for i in range(num_models):
    # Load the model from the checkpoint file   
    model = Brain3DCNN(input_shape=input_shape, output_type='continuous')
    model.load_state_dict(torch.load(f'/path/to/project/models/{model_name}_{i}_model.pth'))  
    # Append the loaded model to the list
    # # Check the state dictionary
    # state_dict = model.state_dict()
    # if not state_dict:
    #     print("The model's state dictionary is empty.")
    # else:
    #     print("Model weights are loaded successfully.")
    trained_models.append(model)

print("Model testing...")
criterion = nn.L1Loss()  # For continuous output_type
mse_criterion = nn.MSELoss()
criterion = criterion.to(device)
mse_criterion = mse_criterion.to(device)

# Evaluate on the test set

# Inject model with M3d-CAM
# model = medcam.inject(model, output_dir="data/ENIGMA/BrainAge/lists/derivatives/attention_maps/", save_maps=True)

# Initialize lists to store predicted values
ensemble_predictions = []
hc_ensemble_predictions = []
dx_ensemble_predictions = []

# Make lists to store the mae and loss across models
model_maes = []
hc_model_maes = []
dx_model_maes = []
model_mses = []
hc_model_mses = []
dx_model_mses = []

# Calculate the total number of batches in the test_loader
total_batches = len(test_loader)
num_hc = len(test_covariates[test_covariates['Dx']==0])
num_dx = len(test_covariates[test_covariates['Dx']==1])

# Loop over each model in the ensemble
for model_index, model in enumerate(trained_models):
    
    # set loss values for each model
    model_loss = 0.0
    model_mse = 0.0
    hc_model_loss = 0.0
    hc_model_mse = 0.0
    dx_model_loss = 0.0
    dx_model_mse = 0.0
    
    # Initialize the model
    model.to(device)
    model.zero_grad()  # Reset model gradients
    model.eval()  # Set the model to evaluation mode
    
    # Initialize variables to store predictions for the current model
    model_predictions = []
    hc_model_predictions = []
    dx_model_predictions = []
    
    # Create a progress bar using tqdm
    progress_bar = tqdm(enumerate(test_loader), total=total_batches, desc=f"Testing Model {model_index + 1}", leave=False)
    
    with torch.no_grad():
        for batch_idx, (batch_inputs, batch_labels) in progress_bar:
            inputs = batch_inputs.to(device)
            labels = batch_labels.to(device)
            
            # Calculate the age for that subject using the current model
            outputs = model(inputs)
            
            # Store the predicted age for the current model
            model_predictions.extend(outputs.cpu().numpy())
            
            # Compute the loss and MSE for the batch using the current model
            loss = criterion(outputs, labels)
            mse = F.mse_loss(outputs, labels)
            model_loss += loss.item() * inputs.size(0)
            model_mse += mse.item() * inputs.size(0)
    
            # Separate loss calculation for each sample
            if test_covariates.loc[batch_idx, 'Dx'] == 0:
                hc_loss = criterion(outputs, labels)
                hc_mse = F.mse_loss(outputs, labels)
                hc_model_loss += hc_loss.item() * inputs.size(0)
                hc_model_mse += hc_mse.item() * inputs.size(0)
                hc_model_predictions.extend(outputs.cpu().numpy())
            if test_covariates.loc[batch_idx, 'Dx'] == 1:
                dx_loss = criterion(outputs, labels)
                dx_mse = F.mse_loss(outputs, labels)
                dx_model_loss += dx_loss.item() * inputs.size(0)
                dx_model_mse += dx_mse.item() * inputs.size(0)
                dx_model_predictions.extend(outputs.cpu().numpy())

            # Update the progress bar
            progress_bar.set_postfix()
            
    # Store the predictions from the current model in the ensemble
    ensemble_predictions.append(pd.Series(model_predictions))
    hc_ensemble_predictions.append(pd.Series(hc_model_predictions))
    dx_ensemble_predictions.append(pd.Series(dx_model_predictions))
    
    # Calculate model overall loss
    model_loss = model_loss / total_batches
    hc_model_loss = hc_model_loss / num_hc
    dx_model_loss = dx_model_loss / num_dx
    model_mse = model_mse / total_batches
    hc_model_mse = hc_model_mse / num_hc
    dx_model_mse = dx_model_mse / num_dx   
    
    model_maes.append(model_loss)
    hc_model_maes.append(hc_model_loss)
    dx_model_maes.append(dx_model_loss)
    model_mses.append(model_mse)
    hc_model_mses.append(hc_model_mse)
    dx_model_mses.append(dx_model_mse)
    
    # print model summary metrics:            
    print('- - - - - - - - - - - - - - - - - - - - - - - - - - - - - -')
    print(f'Model {model_index + 1} MAE: {model_loss:.4f} | MSE: {model_mse:.4f}')
    print(f'Model {model_index + 1} HC MAE: {hc_model_loss:.4f} | HC MSE: {hc_model_mse:.4f}')
    print(f'Model {model_index + 1} Dx MAE: {dx_model_loss:.4f} | Dx MSE: {dx_model_mse:.4f}')
    print('- - - - - - - - - - - - - - - - - - - - - - - - - - - - - -')



# Store the results of each model's individual train and validation metrics
test_result_df = pd.DataFrame({'test_mae': model_maes,
                               'test_mse': model_mses,
                               'hc_test_mae': hc_model_maes,
                               'hc_test_mse': hc_model_mses,
                               'dx_test_mae': dx_model_maes,
                               'dx_test_mse': dx_model_mses
                                })

# Save the DataFrame to a file (e.g., CSV)
test_result_df.to_csv(f'/path/to/project/model_performance/test_performance_{run_id}.csv' , index=False)

# Calculate metrics for the ensemble predictions
final_ensemble_loss = sum(model_maes) / len(trained_models)
final_ensemble_mse = sum(model_mses) / len(trained_models)
final_hc_ensemble_loss = sum(hc_model_maes) / len(trained_models)
final_hc_ensemble_mse = sum(hc_model_mses) / len(trained_models)
final_dx_ensemble_loss = sum(dx_model_maes) / len(trained_models)
final_dx_ensemble_mse = sum(dx_model_mses) / len(trained_models)

# Print the results for the ensemble
print('- - - - - - - - - - - - - - -')
print(f"Ensemble Test MAE: {final_ensemble_loss:.4f}")
print(f"Ensemble Test MSE: {final_ensemble_mse:.4f}")
print(f"HC Ensemble Test MAE: {final_hc_ensemble_loss:.4f}")
print(f"HC Ensemble Test MSE: {final_hc_ensemble_mse:.4f}")
print(f"DX Ensemble Test MAE: {final_dx_ensemble_loss:.4f}")
print(f"DX Ensemble Test MSE: {final_dx_ensemble_mse:.4f}")
print('- - - - - - - - - - - - - - -')

torch.cuda.empty_cache()

############################################
####### Track and log model results ########
############################################

# Set some variables for logging 
device_name = str(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))

# Create a DataFrame to store the predictions
predictions_df = pd.concat(ensemble_predictions)

# Create the DataFrame by concatenating the list elements and use keys parameter
predictions_df = pd.concat(ensemble_predictions, axis=1, keys=[f'{run_id}_{i}' for i in range(len(ensemble_predictions))])
predictions_df[f'{run_id}_Avg'] = predictions_df.mean(axis=1)
predictions_df.to_csv(f'/path/to/project/age_predictions/age_predictions_{run_id}.csv', index=False)

# Filter the columns that contain "Unnamed:" or "path"
cols_to_drop = test_covariates.filter(like='Unnamed:', axis=1).columns.tolist()
cols_to_drop += test_covariates.filter(like='path', axis=1).columns.tolist()

# Drop the filtered columns from the DataFrame
test_covariates = test_covariates.drop(columns=cols_to_drop)
test_covariates['Predicted_Age'] = predictions_df[f'{run_id}_Avg']
test_covariates['PAD'] = test_covariates['Predicted_Age'] - test_covariates['Age']

# Save the new covariates with PAD
test_covariates.to_csv('/path/to/project/analysis_covariates.csv', index=False)

# Execute the logging script and pass the variables as arguments
command = f"/path/to/project/model_logging_ensemble.py {model_name} {today} {training_time} {device_name} {data_normalized} {data_augmented} {max_grad_norm} {num_epochs} {lr} {batch_size} {optimizer_name} {sched_name} {ensemble_train_mse} {ensemble_train_mae} {final_ensemble_mse} {final_ensemble_loss} {ensemble_val_mae} {ensemble_val_mse} {run_id} {final_hc_ensemble_loss} {final_hc_ensemble_mse} {final_dx_ensemble_loss} {final_dx_ensemble_mse} {num_models}"

exit_code = os.system(command)
print('Model results logged.', flush=True)

command = f"/path/to/project/code/PyTorch_model_figures.py {run_id}"
exit_code = os.system(command)
print('Figures saved.', flush=True)

print('All done!', flush=True)
