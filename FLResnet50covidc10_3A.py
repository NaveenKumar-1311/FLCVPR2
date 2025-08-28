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

torch.manual_seed(109)
np.random.seed(109)

if torch.cuda.is_available():  
    cuda3 = torch.device('cuda:0') 
else:  
    cuda3 = torch.device('cpu') 


NUM_CLASSES = 2
IMG_SIZE = 224

data_transforms = transformations = transforms.Compose([
    transforms.Resize((IMG_SIZE,IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

train_dataset = datasets.ImageFolder('./Covid19_train', transform=data_transforms)
num_train = len(train_dataset)
print('number of training samples :', num_train)


# In[8]:


# train_sampler, test_sampler = torch.utils.data.random_split(train_dataset, (round(0.8*len(train_dataset)), round(0.2*len(train_dataset))))

def create_clients(data, num_clients, initial, alpha):
    client_names = ['{}_{}'.format(initial, i+1) for i in range(num_clients)]
    training_data_size = len(data)

    # create a dirichlet distribution with concentration parameter alpha
    proportions = np.random.dirichlet(np.ones(num_clients)*alpha)

    # calculate the number of data samples for each client
    shard_sizes = (proportions * training_data_size).astype(int)
   
    shards = []
    start_idx = 0
    # assign data shards to each client
    for i in range(num_clients):
        shard = torch.utils.data.Subset(data, range(start_idx, start_idx + shard_sizes[i]))
        shards.append(shard)
        start_idx += shard_sizes[i]
        
    for i in range(len(shards)):
        print('client {}: data size: {}'.format(client_names[i], len(shards[i])))
        
    return {client_names[i]: shards[i] for i in range(len(client_names))}

clients = create_clients(train_dataset, num_clients=10,initial='clients', alpha=1)
print('Clients created..done')


# clients={}
# for i in range(4):  
#     train_dataset = datasets.ImageFolder('./Covid19/train/IID/Client'+str(i+1), transform=data_transforms)
#     shard = torch.utils.data.Subset(train_dataset,range(len(train_dataset)))
#     clients["Client_"+str(i+1)] = shard


def batch_data(data_shard, bs=2):

    trainloader = torch.utils.data.DataLoader(data_shard, batch_size=bs,
                                            shuffle=False, drop_last= True, num_workers=2)
    
    return trainloader

clients_batched = dict()
for (client_name, data) in clients.items():
    clients_batched[client_name] = batch_data(data)

test_dataset = datasets.ImageFolder('./Covid19/test', transform=data_transforms)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=2,
                                            shuffle=False, num_workers=2, drop_last=True)


# Define the ResNet model
# custom_model = models.resnet50(pretrained=True)
# for param in custom_model.parameters():
#     param.requires_grad = False
# num_features = custom_model.fc.in_features
# custom_model.fc = nn.Linear(num_features, 2) 

# v31
# custom_model = models.resnet50()
# # for param in custom_model.parameters():
# #     param.requires_grad = False
# num_features = custom_model.fc.in_features
# custom_model.fc = nn.Linear(num_features, 2) 

# #v32
# # Load VGG16 model
# custom_model = models.vgg16(pretrained=True)
# # Freeze all the model parameters
# for param in custom_model.parameters():
#     param.requires_grad = False
# # Get the number of input features for the last layer
# num_features = custom_model.classifier[-1].in_features
# # Replace the last layer with a new fully connected layer with 2 output classes
# custom_model.classifier[-1] = nn.Linear(num_features, 2)

# v33
# Define the ResNet model
# custom_model = models.resnet18(pretrained=True)
# for param in custom_model.parameters():
#     param.requires_grad = False
# num_features = custom_model.fc.in_features
# custom_model.fc = nn.Linear(num_features, 2) 


#v34
# custom_model = models.googlenet(pretrained=True)
# # Freeze training for all layers
# for param in custom_model.parameters():
#     param.require_grad = False

# # Newly created modules have require_grad=True by default
# num_features = custom_model.fc.in_features
# features = list(custom_model.fc.children())[:-1] # Remove last layer
# features.extend([nn.Linear(num_features, 2)]) # Add our layer with 4 outputs
# custom_model.classifier = nn.Sequential(*features) # Replace the model classifier


#v35
# custom_model = models.alexnet(pretrained=True)
# # Freeze training for all layers
# for param in custom_model.features.parameters():
#     param.require_grad = False

# # Newly created modules have require_grad=True by default
# num_features = custom_model.classifier[6].in_features
# features = list(custom_model.classifier.children())[:-1] # Remove last layer
# features.extend([nn.Linear(num_features, 2)]) # Add our layer with 4 outputs
# custom_model.classifier = nn.Sequential(*features) # Replace the model classifier

#v36
custom_model = models.densenet121(pretrained=True)
# Freeze training for all layers
for param in custom_model.features.parameters():
    param.require_grad = False
# Newly created modules have require_grad=True by default
num_features = custom_model.classifier.in_features
features = list(custom_model.classifier.children())[:-1] # Remove last layer
features.extend([nn.Linear(num_features, 2)]) # Add our layer with 4 outputs
custom_model.classifier = nn.Sequential(*features) # Replace the model classifier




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

def test(global_model, test_loader):
    global_model.eval()
    loss = nn.CrossEntropyLoss()
    test_loss = 0
    correct = 0
    test_size = len(test_loader.dataset)
    predictions = []
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(cuda3), target.to(cuda3)
            output = global_model(data)
            test_loss += loss(output, target) 
            pred = output.argmax(dim=1, keepdim=True)
            predictions.append(pred.tolist())
            correct += pred.eq(target.view_as(pred)).sum().item()
            del data
            del target
    test_loss /= test_size
    acc = correct / test_size

    return acc, test_loss


global_model = custom_model.to(cuda3)

learning_rate = 0.01 
global_epochs = 500
local_epochs = 10

prevacc = 0
trainloss = []
testloss = []

stoppingcriteria_global=[]
stoppingcriteria_local = 0

optimizer  = torch.optim.SGD(global_model.parameters(), lr=learning_rate)
criterion  = nn.CrossEntropyLoss()

GTA = []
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
        for epoch in range(local_epochs):
            client_data_size = 0
            for batch_idx, (data, target) in enumerate(clients_batched[client]):
                # if client == "Client_1":
                #     for j in range (0, 2):
                #         target[j] = torch.tensor(2) - 1 - target[j]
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
                print("Breaking epoch for:", client, " is ", epoch)
                break
            else:
                stoppingcriteria_local = loss
        
        if client == "clients_1":
            trainloss.append(loss.item())
            print(trainloss)
        
        client_models.append(local_model)
        clients_data_list.append(client_data_size)
        del local_model

    tot_data = sum(clients_data_list)
    scaling_factor = [client_data / tot_data for client_data in clients_data_list]
    client_models = scale_model_weights(client_models, scaling_factor)
    global_model = server_aggregate(global_model,client_models)
    
    global_acc, global_loss = test(global_model, test_loader)
    print('global_epochs: {} | global_loss: {} | augment global_accuracy: {}'.format(g_epoch+1, global_loss, global_acc))
    GTA.append(global_acc)
    testloss.append(global_loss.item())
    print(testloss)
    np.save('./FLsahaj-resnet50-covid19-iid-v3-dpaslf10cv36.npy', GTA)
    np.save('./FLsahaj-resnet50-covid19-iid-v3-dpaslf-trainloss10cv36.npy', trainloss)
    np.save('./FLsahaj-resnet50-covid19-iid-v3-dpaslf-testloss10cv36.npy', testloss)

    # if global_acc > prevacc:
    #     torch.save(global_model.state_dict(),'./best_globalmodel.pt')
    #     prevacc = global_acc

    if g_epoch < 30:
        stoppingcriteria_global.append(global_loss.item())
    else:
        if all(global_loss <= val for val in stoppingcriteria_global[10:30]):
            stoppingcriteria_global[len(stoppingcriteria_global)-1] = global_loss.item()
        else:
            print("Breaking global epoch is ", g_epoch)
            break

print('Federated learning process completed...ok')
print('--------------------------------')


