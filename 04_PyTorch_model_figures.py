a#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind, levene, pointbiserialr, pearsonr, linregress


# Set directories
data_dir_images = '/path/to/project/BIDS/'
data_dir_cov = '/path/to/project/lists/covariates/'
data_path = '/path/to/project/code/data/'

model_log_df = pd.read_csv('/path/to/project/lists/derivatives/model_results.csv')
covariates = pd.read_csv('/path/to/project/lists/derivatives/analysis_covariates.csv')

run_id = sys.argv[1]

###########################################
######### Generate some figures ###########
###########################################


# Create a list of colors for each group (0 and 1)
colors = ['blue', 'red']

# Create a list of markers for each group (you can use any marker style you like)
markers = ['o', '^']

# Create the scatter plot for each group
plt.figure(figsize=(8, 6))  # Optional: Set the figure size

for group in [0, 1]:
    group_indices = covariates['Dx'] == group
    plt.scatter(covariates['Age'][group_indices], covariates['Predicted_Age'][group_indices], c=colors[group], marker=markers[group], label=f'Dx = {group}', s=50, alpha=0.6, edgecolors='k')

# Add labels and title
plt.xlabel('Age')
plt.ylabel('Predicted Age')
plt.title('Scatter Plot of Age vs. Predicted Age by Diagnosis')

# Optionally add a diagonal line (y=x) for reference
plt.plot([min(covariates['Age']), max(covariates['Age'])], [min(covariates['Age']), max(covariates['Age'])], linestyle='--', color='gray', alpha=0.5)

# Show legend to differentiate the groups
plt.legend()

# Show the plot
plt.show()

# Save the plot
plt.savefig(f'/path/to/project/lists/derivatives/figures/model_logging/AGE_PAD_scatter_{run_id}.png')

# Plot histogram for the "PAD" column
plt.hist(covariates['PAD'], bins=100)  # Adjust the number of bins as needed
plt.xlabel('PAD')
plt.ylabel('Frequency')
plt.title('Histogram of PAD')
# Save the plot
plt.savefig(f'/path/to/project/lists/derivatives/figures/model_logging/PAD_hist_{run_id}.png')
