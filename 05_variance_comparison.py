#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import itertools
import pandas as pd
from scipy.stats import levene
import matplotlib as plt
import seaborn as sns

#########################
### Define Functions  ###
#########################

def pairwise_levene_tests(groups, center='median'):
    results = []
    for (name1, data1), (name2, data2) in itertools.combinations(groups.items(), 2):
        stat, p_val = levene(data1, data2, center=center)
        results.append({
            'Group1': name1,
            'Group2': name2,
            'Levene_statistic': stat,
            'p_value': p_val
        })
    results_df = pd.DataFrame(results)
    return results_df

test_covariates = pd.read_csv('/path/to/project/lists/derivatives/analysis_covariates.csv')

gad_under25 = (test_covariates['Dx'] == 1) & (test_covariates['Age'] < 25)
hc_under25 = (test_covariates['Dx'] == 0) & (test_covariates['Age'] < 25)
gad_over25 = (test_covariates['Dx'] == 1) & (test_covariates['Age'] > 25)
hc_over25 = (test_covariates['Dx'] == 0) & (test_covariates['Age'] > 25)
gad_under25 = test_covariates[gad_under25]
hc_under25 = test_covariates[hc_under25]
gad_over25 = test_covariates[gad_over25]
hc_over25 = test_covariates[hc_over25]

groups = {
    'GAD_<25': gad_under25,   
    'HC_<25': hc_under25,     
    'GAD_>25': gad_over25,    
    'HC_>25': hc_over25      
}

#levene test
levene_stat, levene_p = levene(*groups.values(), center='median')
print("Levene's test statistic:", levene_stat)
print("p-value:", levene_p)
data = {
    'Group': ['GAD_<25', 'HC_<25', 'GAD_>25', 'HC_>25'],
    'Variance': [np.var(gad_under25['PAD']), 
                 np.var(hc_under25['PAD']), 
                 np.var(gad_over25['PAD']), 
                 np.var(hc_over25['PAD'])]
}

#plot results
plt.figure(figsize=(10, 6))
sns.violinplot(x='Group', y='PAD', data=test_covariates.assign(
    Group = test_covariates.apply(
        lambda row: 'GAD_<25' if (row['Dx'] == 1 and row['Age'] < 25)
        else ('HC_<25' if (row['Dx'] == 0 and row['Age'] < 25)
        else ('GAD_>25' if (row['Dx'] == 1 and row['Age'] >= 25)
        else 'HC_>25')), axis=1)
))
plt.title("Distribution of PAD by Group")
plt.xlabel("Group")
plt.ylabel("PAD")
plt.savefig('/path/to/project/violin_plot.png', dpi=300, bbox_inches='tight')
plt.show()

# bar chart
plt.figure(figsize=(8,6))
sns.barplot(x='Group', y='Variance', data=data, palette='viridis')
plt.title("Variance of PAD by Group")
plt.ylabel("Sample Variance")
plt.xlabel("Group")
plt.savefig('/home/richiercj/bar_plot.png', dpi=300, bbox_inches='tight')
plt.show()

groups = {
    'GAD_<25': gad_under25,   
    'HC_<25': hc_under25,     
    'GAD_>25': gad_over25,    
    'HC_>25': hc_over25       
}

results_df = pairwise_levene_tests(groups, center='median')
print(results_df)
desc_stats = {}

for group_name, data in groups.items():
    arr = np.array(data)
    desc_stats[group_name] = {
        'Count': len(arr),
        'Mean': np.mean(arr),
        'Median': np.median(arr),
        'Std': np.std(arr, ddof=1),
        'Variance': np.var(arr, ddof=1),
        'Min': np.min(arr),
        '25%': np.percentile(arr, 25),
        '50%': np.percentile(arr, 50), 
        '75%': np.percentile(arr, 75),
        'Max': np.max(arr)
    }
desc_stats_df = pd.DataFrame(desc_stats).T
print(desc_stats_df)
