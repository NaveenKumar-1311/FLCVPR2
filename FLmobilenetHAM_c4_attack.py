import torch
from torchvision import utils as vutils, datasets, transforms
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.sampler import SubsetRandomSampler
from torch import nn
from torch.autograd import Variable
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from model410 import FixCapsNet

from tqdm import tqdm
import numpy as np
import pandas as pd
import random
from imutils import paths
from random import randint
import os
from PIL import Image as Image
from torchsummary import summary


torch.manual_seed(109)
np.random.seed(109)

if torch.cuda.is_available():  
    cuda3 = torch.device('cuda:0') 
else:  
    cuda3 = torch.device('cpu') 


# In[6]:


data_transform = {
    "train": transforms.Compose([transforms.RandomResizedCrop((299, 299)),
                                 transforms.RandomVerticalFlip(),
                                 transforms.ToTensor(),
                                 transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]),
    "val": transforms.Compose([transforms.Resize((308,308)),
                               transforms.CenterCrop((299, 299)),
                               transforms.ToTensor(),
                               transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
                              ])
    }


clients={}
for i in range(4):  
    train_dataset = datasets.ImageFolder('/media/data/naveen/fgcs/flmedical/Train_Split_4/client_'+str(i+1), transform=data_transform["train"])
    shard = torch.utils.data.Subset(train_dataset,range(len(train_dataset)))
    clients["Client_"+str(i+1)] = shard
    print("Client:",str(i+1), len(train_dataset))

BatchSize = 128
T_size = 31
nw = min([os.cpu_count(), BatchSize if BatchSize > 1 else 0, 10])
pin_memory = True

def batch_data(data_shard):

    trainloader = torch.utils.data.DataLoader(data_shard, batch_size=BatchSize,pin_memory=pin_memory,
                                           shuffle=True, num_workers=nw)
    
    return trainloader


clients_batched = dict()
for (client_name, data) in clients.items():
    clients_batched[client_name] = batch_data(data)

test_dataset = datasets.ImageFolder(root=os.path.join('/media/data/naveen/fgcs/flmedical/',"Test"),
                                      transform=data_transform["val"])



test_loader = torch.utils.data.DataLoader(test_dataset,batch_size=T_size,pin_memory=pin_memory,
                                          shuffle=False, num_workers=nw)

print('total test data: ', len(test_dataset))

def to_one_hot(x, length):
    batch_size = x.size(0)
    x_one_hot = torch.zeros(batch_size, length)
    for i in range(batch_size):
        x_one_hot[i, x[i]] = 1.0
    return x_one_hot

# Create capsule network.
conv_outputs = 128 #128_Feature_map
num_primary_units = 8
primary_unit_size = 16 * 6 * 6
output_unit_size = 16
img_size = 299
custom_model = FixCapsNet(conv_inputs= 3,
                     conv_outputs=conv_outputs,
                     num_primary_units=num_primary_units,
                     primary_unit_size=primary_unit_size,
                     output_unit_size=output_unit_size,
                     num_classes=7,
                     init_weights=True,mode="128")

custom_model = custom_model.to(cuda3)
summary(custom_model,(3,img_size,img_size))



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


def test(global_model):
    global_model.eval()
    global best_acc,evl_result,evl_tmp_result,net_parameters
    cor_loss,correct,tmp_size, Acc=  0, 0, 0, 0
    evl_tmp_result = torch.zeros(7,7)
    steps_num = len(test_loader)#len(test_loader) * T_size
    # tmp_size = 128
    # print(f'\033[66m{img_title} ==> testing ...\033[0m')
    correct=0
    with torch.no_grad():
        for data, target in test_loader:
            target_indices = target
            data, target = Variable(data).to(cuda3), Variable(target).to(cuda3)
            output = global_model(data)#torch.Size([batch_size, 7, 16, 1])
            v_mag = torch.sqrt(torch.sum(output**2, dim=2, keepdim=True))
            pred = v_mag.data.max(1, keepdim=True)[1]
            correct += pred.eq(target.view_as(pred)).sum().item()
    return (correct/1512)
#************************************************************************Old****************************************

global_model = custom_model.to(cuda3)

global_model.train()

learning_rate = 0.123 
global_epochs = 500
local_epochs = 1

prevacc = 0
trainloss = []
testloss = []

stoppingcriteria_global=[]
stoppingcriteria_local = 0

optimizer  = torch.optim.Adam(global_model.parameters(), lr=learning_rate)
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
        optimizer  = torch.optim.Adam(local_model.parameters(), lr=learning_rate)
        local_model.train()
        stoppingcriteria_local = 0
        for epoch in range(local_epochs):
            client_data_size = 0
            for batch_idx, (data, target) in enumerate(clients_batched[client]):
                if client == "Client_1":
                    for j in range (0, len(data)):
                        # print(target[j].value)
                        a = random.randint(0,6)
                        while(a == target[j].item()):
                            a = random.randint(0,6)
                        # print(a, target[j].item())
                        target[j] = torch.tensor(a)
                target_one_hot = to_one_hot(target, length=7)
                client_data_size += len(target)
                data, target = Variable(data).to(cuda3), Variable(target_one_hot).to(cuda3)
                optimizer.zero_grad()
                output = local_model(data)
                loss = custom_model.loss(output, target)
                loss.backward()
                optimizer.step()
                del data
                del target
            # if stoppingcriteria_local > loss:
            
            #     print("Breaking epoch for:", client, " is ", epoch)
            #     break
            # else:
            #     stoppingcriteria_local = loss
        
        if client == "client_1":
            trainloss.append(loss.item())
        
        client_models.append(local_model)
        clients_data_list.append(client_data_size)
        del local_model

    tot_data = sum(clients_data_list)
    scaling_factor = [client_data / tot_data for client_data in clients_data_list]
    client_models = scale_model_weights(client_models, scaling_factor)
    global_model = server_aggregate(global_model,client_models)
    global_acc=test(global_model)
    print(g_epoch+1, global_acc)
    GTA.append(global_acc)
    np.save('./FLsahaj-resnet50-ham10000-iid-fixcapsc16c4-1A_fromscratch.npy', GTA)
    if global_acc > prevacc:
        torch.save(global_model.state_dict(),'./best_globalmodel_ham10000_fixcapsc16c4_1Afromscratch.pt')
        prevacc = global_acc

print('Federated learning process completed...ok')
print('--------------------------------')


