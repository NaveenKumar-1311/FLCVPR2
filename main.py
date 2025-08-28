import torch
from torchvision import utils as vutils, datasets, transforms
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.sampler import SubsetRandomSampler
from torch import nn
from torch.autograd import Variable
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from tqdm import tqdm
import numpy as np
import pandas as pd
import random
from imutils import paths
from random import randint
import os
from PIL import Image as Image

import matplotlib.pyplot as plt
import scipy as stats

torch.manual_seed(109)
np.random.seed(109)



if torch.cuda.is_available():  
    cuda3 = torch.device('cuda:3') 
else:  
    cuda3 = torch.device('cpu') 

NUM_CLASSES = 2
IMG_SIZE = 224

data_transforms = transformations = transforms.Compose([
    transforms.Resize((IMG_SIZE,IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])


clients={}
for i in range(4):  
    train_dataset = datasets.ImageFolder('./Data/Client'+str(i+1), transform=data_transforms)
    shard = torch.utils.data.Subset(train_dataset,range(len(train_dataset)))
    clients["Client_"+str(i+1)] = shard


def batch_data(data_shard, bs=2):

    trainloader = torch.utils.data.DataLoader(data_shard, batch_size=bs,
                                            shuffle=False, drop_last= True, num_workers=2)
    
    return trainloader

clients_batched = dict()
for (client_name, data) in clients.items():
    clients_batched[client_name] = batch_data(data)

test_dataset = datasets.ImageFolder('./test', transform=data_transforms)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=2,
                                            shuffle=False, num_workers=2, drop_last=True)




custom_model = models.resnet50(pretrained=True)
for param in custom_model.parameters():
    param.requires_grad = False
num_features = custom_model.fc.in_features
custom_model.fc = nn.Linear(num_features, 2) 

def scale_model_weights(client_models, weight_multiplier_list):
    client_model = client_models[0].state_dict()
    for i in range(len(client_models)):
      for k in client_model.keys():
        client_models[i].state_dict()[k].float()*weight_multiplier_list[i]

    return client_models

def server_aggregate(global_model, client_models):
    global_dict = global_model.state_dict()
    for k in global_dict.keys():
        global_dict[k] = torch.stack([client_models[i].state_dict()[k].float() for i in range(len(client_models))], 0).mean(0)
    global_model.load_state_dict(global_dict)
    return global_model

def threat(model, images, labels, step_size, k, eps, num_classes, loss_fn):
    if k > 1:
        x = (images.detach().to(cuda3) + torch.zeros_like(images, requires_grad=False).uniform_(-eps, eps).to(cuda3)).to(cuda3)
    else:
        x = images
    for i in range(k):
        x.requires_grad_()
        if x.grad is not None:
            x.grad.data.fill_(0)

        with torch.enable_grad():
            z_adv = model(x)
            if loss_fn == 'ce':
                loss = nn.CrossEntropyLoss(reduce=False)(z_adv, labels.to(cuda3)).sum()
            else:
                loss = None
            grad = torch.autograd.grad(loss, [x])[0]

        x_adv = x.data + step_size * torch.sign(grad.data)

        x_adv = torch.clamp(x_adv, 0, 1)
        x_adv = x_adv.to(cuda3)  #
        images = images.to(cuda3)  # 
    return Variable(x_adv)

def test(global_model, test_loader):
    global_model.eval()
    loss = nn.CrossEntropyLoss()
    test_loss = 0
    correct = 0
    test_size = len(test_loader.dataset)
    predictions = []
    batch=0
    with torch.no_grad():
        for data, target in test_loader:
            
            data, target = data.to(cuda3), target.to(cuda3)
            output = global_model(data)
            test_loss += loss(output, target) 
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            del data
            del target
    test_loss /= test_size
    acc = correct / test_size
    return acc, test_loss


global_model = custom_model.to(cuda3)
global_model.train()

noise_level = 0.01

client_names= list(clients_batched.keys())
mean={}
cov={}
for client in tqdm(client_names):
    print(client)
    features= []
    for batch_idx, (data, target) in enumerate(clients_batched[client]):
        with torch.no_grad():
            features.append(global_model.forward(data.to(cuda3)))
    print("Features of ............................"+str(client))
    mean_tensor = torch.mean(torch.stack(features), dim=0)
    mean_tensor = torch.mean(mean_tensor, dim=0)
    stacked_tensors = torch.stack(features)
    covariance = torch.var(stacked_tensors.view(stacked_tensors.size(0), -1), dim=0)
    mean[client]=mean_tensor.flatten() + 0.05
    noise = torch.eye(covariance.size(0)) * noise_level
    cov[client]=covariance + noise.to(cuda3)

tensor_list = list(mean.values())
stacked_tensors = torch.stack(tensor_list)
mean_per_feature = torch.mean(stacked_tensors, dim=0)
tensor_list = [value for value in cov.values()]
stacked_tensors = torch.stack(tensor_list)
mean_per_column = torch.mean(stacked_tensors, dim=0)

mean_rows_1_and_3 = torch.mean(mean_per_column[[0, 2], :], dim=0)
mean_rows_2_and_4 = torch.mean(mean_per_column[[1, 3], :], dim=0)
final_mean = mean_per_feature 
final_var = mean_rows_1_and_3.view(2,2)

learning_rate = 0.01 
global_epochs = 500
local_epochs = 3

prevacc = 0
trainloss = []
testloss = []

stoppingcriteria_global=[]
stoppingcriteria_local = 0

optimizer  = torch.optim.SGD(global_model.parameters(), lr=learning_rate)
criterion  = nn.CrossEntropyLoss()

GTA = []
client1acc = []
client2acc = []
client3acc = []
client4acc = []

for g_epoch in range(global_epochs):

    client_names= list(clients_batched.keys())
    
    client_names_sel = client_names
    print(client_names_sel)
    
    client_models = []
    scaling_factor = []
    clients_data_list = []

    for client in tqdm(client_names_sel):
        local_model = custom_model.to(cuda3)
        local_model.load_state_dict(global_model.state_dict())
        optimizer  = torch.optim.SGD(local_model.parameters(), lr=learning_rate)
        loss_func  = nn.CrossEntropyLoss()
        local_model.train()
        stoppingcriteria_local = 0
        for epoch in range(local_epochs):
            client_data_size = 0
            for batch_idx, (data, target) in enumerate(clients_batched[client]):
                if client != "Client_1":
                    data = threat(local_model, data, target, 0.31/10.0,10, 0.31, 2, 'ce')
                features = (global_model.forward(data.to(cuda3)))
                for i in features:
                    y_mu = i - final_mean 
                    inv_covmat = torch.linalg.inv(final_var)
                    left = torch.matmul(y_mu.unsqueeze(0), inv_covmat)
                    mahal = torch.matmul(left, y_mu.unsqueeze(0).T)
                    if(mahal<500):
                        client_data_size += len(target)
                        data, target = data.to(cuda3), target.to(cuda3)
                        optimizer.zero_grad()
                        output = local_model(data)
                        loss = criterion(output, target.long())
                        loss.backward()
                        optimizer.step()
                        del data
                        del target

                        if stoppingcriteria_local > loss:
                            break
                        else:
                            stoppingcriteria_local = loss
        client_models.append(local_model)
        clients_data_list.append(38)
        del local_model

    tot_data = sum(clients_data_list)
    scaling_factor = [client_data / tot_data for client_data in clients_data_list]
    client_models = scale_model_weights(client_models, scaling_factor)
    global_model = server_aggregate(global_model,client_models)
    
    global_acc, global_loss = test(global_model, test_loader)
    print('global_epochs: {} | global_loss: {} | augment global_accuracy: {}'.format(g_epoch+1, global_loss, global_acc))
    GTA.append(global_acc)

print('Federated learning process completed...ok')
print('--------------------------------')


