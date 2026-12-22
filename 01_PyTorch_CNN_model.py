#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch.nn as nn
import numpy as np

##########################
#### Define the model ####
##########################

class Brain3DCNN(nn.Module):
    def __init__(self, input_shape, reg_penalty=0.001, output_type='continuous'):
        super(Brain3DCNN, self).__init__()

        # Convolution block 1
        self.conv1 = nn.Conv3d(input_shape[1], 8, kernel_size=(3, 3, 3), padding=1)
        self.bn1 = nn.BatchNorm3d(8)
        self.conv2 = nn.Conv3d(8, 8, kernel_size=(3, 3, 3), padding=1)
        self.bn2 = nn.BatchNorm3d(8)
        self.pool1 = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=2)

        # Convolution block 2
        self.conv3 = nn.Conv3d(8, 16, kernel_size=(3, 3, 3), padding=1)
        self.bn3 = nn.BatchNorm3d(16)
        self.conv4 = nn.Conv3d(16, 16, kernel_size=(3, 3, 3), padding=1)
        self.bn4 = nn.BatchNorm3d(16)
        self.pool2 = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=2)

        # Convolution block 3
        self.conv5 = nn.Conv3d(16, 32, kernel_size=(3, 3, 3), padding=1)
        self.bn5 = nn.BatchNorm3d(32)
        self.conv6 = nn.Conv3d(32, 32, kernel_size=(3, 3, 3), padding=1)
        self.bn6 = nn.BatchNorm3d(32)
        self.pool3 = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=2)

        # Convolution block 4
        self.conv7 = nn.Conv3d(32, 64, kernel_size=(3, 3, 3), padding=1)
        self.bn7 = nn.BatchNorm3d(64)
        self.conv8 = nn.Conv3d(64, 64, kernel_size=(3, 3, 3), padding=1)
        self.bn8 = nn.BatchNorm3d(64)
        self.pool4 = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=2)

        # Convolution block 5
        self.conv7b = nn.Conv3d(64, 128, kernel_size=(3, 3, 3), padding=1)
        self.bn7b = nn.BatchNorm3d(128)
        self.conv8b = nn.Conv3d(128, 128, kernel_size=(3, 3, 3), padding=1)
        self.bn8b = nn.BatchNorm3d(128)
        self.pool4b = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=2)

        # Flatten network
        self.flatten = nn.Flatten()     
        self.fc1 = nn.Linear(1024, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 32)
        self.dropout = nn.Dropout(0.5)

        # Output layer
        if output_type == 'continuous':
            self.output = nn.Linear(32, 1)
            self.output_activation = nn.ReLU()
        elif output_type == 'binary':
            self.output = nn.Linear(32, 1)
            self.output_activation = nn.Sigmoid()

    def forward(self, x):
        
        # Convolution block 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = nn.ReLU()(x)   
        x = self.conv2(x)
        x = self.bn2(x)
        x = nn.ReLU()(x)   
        x = self.pool1(x)
    
        # Convolution block 2
        x = self.conv3(x)
        x = self.bn3(x)
        x = nn.ReLU()(x)   
        x = self.conv4(x)
        x = self.bn4(x)
        x = nn.ReLU()(x)   
        x = self.pool2(x)
    
        # Convolution block 3
        x = self.conv5(x)
        x = self.bn5(x)
        x = nn.ReLU()(x)   
        x = self.conv6(x)
        x = self.bn6(x)
        x = nn.ReLU()(x)    
        x = self.pool3(x)
    
        # Convolution block 4
        x = self.conv7(x)
        x = self.bn7(x)
        x = nn.ReLU()(x)    
        x = self.conv8(x)
        x = self.bn8(x)
        x = nn.ReLU()(x)    
        x = self.pool4(x)
   
        # Convolution block 5
        x = self.conv7b(x)
        x = self.bn7b(x)
        x = nn.ReLU()(x)            
        x = self.conv8b(x)
        x = self.bn8b(x)
        x = nn.ReLU()(x)            
        x = self.pool4b(x)
    
        # Flatten/fully connected
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
   
        # Output layer
        x = self.output(x)
        x = self.output_activation(x)
    
        return x

