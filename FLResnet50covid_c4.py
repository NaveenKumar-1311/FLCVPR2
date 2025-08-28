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
from causaladv_utils import pgd, set_deterministic, get_dataset, get_args_cifar10, init_anchor, PredYWithS,get_s_pre, SoftCrossEntropy, Basis

torch.manual_seed(109)
np.random.seed(109)

if torch.cuda.is_available():  
    cuda3 = torch.device('cuda:2') 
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
    train_dataset = datasets.ImageFolder('./IID/Client'+str(i+1), transform=data_transforms)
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



# Define the ResNet model
custom_model = models.resnet50(pretrained=True)
for param in custom_model.parameters():
    param.requires_grad = False
num_features = custom_model.fc.in_features
custom_model.fc = nn.Linear(num_features, 2) 

# custom_model = models.resnet50(pretrained=True)
# for param in custom_model.parameters():
#     param.requires_grad = False
# num_features = custom_model.fc.in_features
# custom_model.fc = nn.Linear(num_features, 2)

# custom_model = models.mobilenet_v3_small(pretrained=True)
# # print(custom_model)
# for param in custom_model.parameters():
#     param.requires_grad = False
# num_features = custom_model.classifier[-1].in_features
# # Replace the last layer with a new fully connected layer with 2 output classes
# custom_model.classifier[-1] = nn.Linear(num_features, 2)

#Original trained model; donot freeze cnn layers and train on augmented data


#v41
# Load VGG16 model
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
# custom_model = models.densenet121(pretrained=True)
# # Freeze training for all layers
# for param in custom_model.features.parameters():
#     param.require_grad = False
# # Newly created modules have require_grad=True by default
# num_features = custom_model.classifier.in_features
# features = list(custom_model.classifier.children())[:-1] # Remove last layer
# features.extend([nn.Linear(num_features, 2)]) # Add our layer with 4 outputs
# custom_model.classifier = nn.Sequential(*features) # Replace the model classifier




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
    batch=0
    with torch.no_grad():
        for data, target in test_loader:
            
            data, target = data.to(cuda3), target.to(cuda3)
            output = global_model(data)
            test_loss += loss(output, target) 
            pred = output.argmax(dim=1, keepdim=True)
            # predictions.append(pred.tolist())
            correct += pred.eq(target.view_as(pred)).sum().item()
            # Check if pred is not equal to target
            # if not pred.eq(target.view_as(pred)).all():
            #     print(f"Mismatch in Batch {batch}, Image Numbers:")
            #     print(pred, target)
            #     # for index in mismatched_indices:
            #     #     print(f"Image Number: {index.item()}")

            # batch+=1
            del data
            del target
    test_loss /= test_size
    acc = correct / test_size
    # print(correct)
    return acc, test_loss


global_model = custom_model.to(cuda3)

# global_model.load_state_dict(torch.load('./best_globalmodel_aug_train5_pre.pt'))
# global_acc, global_loss = test(global_model, test_loader)
# print(global_acc)


global_model.train()

# batch_id = [4,15,22,23]  # Replace with your batch ID
# image_number = [1,1,0,1]  # Replace with your image number

# file_paths, labels = zip(*test_loader.dataset.samples)

# for i in range(4):
#     file_path = file_paths[batch_id[i] * test_loader.batch_size + image_number[i]]
#     print("File Path:", file_path)
# print(file_paths, labels)

# Get misclassified image names
# misclassified_names = [test_dataset.imgs[i][0] for i in misclassified_indices]


# model_robust(test_model, num_steps=50, loss_fn='ce', adaptive=adaptive_attack, model_g=G, basis=B)

# images = pgd_attack(model, images, labels, 0.031/10.0, 50, 0.031, 2, 'ce')

# epsilon = 0.031

# if num_steps == 1:
#     step_size = epsilon
# else:
#     step_size = epsilon / 10.0


#*********************************************************

def pgd_attack(model, images, labels, step_size, k, eps, num_classes, loss_fn):
    # 1. initialization
    if k > 1:
        x = (images.detach().to(cuda3) + torch.zeros_like(images, requires_grad=False).uniform_(-eps, eps).to(cuda3)).to(cuda3)
        x = torch.clamp(x, 0.0, 1.0)
    else:
        x = images

    # 2. update adversarial examples
    for i in range(k):
        x.requires_grad_()
        if x.grad is not None:
            x.grad.data.fill_(0)

        with torch.enable_grad():
            z_adv = model(x)
            if loss_fn == 'ce':
                loss = nn.CrossEntropyLoss(reduce=False)(z_adv, labels.to(cuda3)).sum()
            elif loss_fn == 'cw':
                loss = cw_loss(z_adv, labels, num_classes=num_classes).sum()
            else:
                loss = None
            grad = torch.autograd.grad(loss, [x])[0]

        x_adv = x.data + step_size * torch.sign(grad.data)
        x_adv = x_adv.to(cuda3)  # Move x_adv to cuda:3
        images = images.to(cuda3)  # Move images to cuda:3
        # eps = eps.to(cuda3)
        x = Variable(torch.clamp(torch.min(torch.max(x_adv, images - eps), images + eps), 0.0, 1.0))
    return x


#*********************************************************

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
                if client == "Client_1":
                    # for j in range (0, 2):
                    #     target[j] = torch.tensor(2) - 1 - target[j]
                    data = pgd_attack(local_model, data, target, 0.031/10.0, 50, 0.031, 2, 'ce')
                    client_data_size += len(target)
                    data, target = data.to(cuda3), target.to(cuda3)
                    optimizer.zero_grad()
                    output = local_model(data)
                    loss = criterion(output, target.long())
                    loss.backward()
                    optimizer.step()
                    del data
                    del target
        if client != "Client_1":
            # Initialize model and basis
            basis = None
            print('Initialize anchor')
            anchor = init_anchor(weight=local_model.fc[0].weight.data.detach())
            v_space = Basis(anchor=anchor)
            model_g = PredYWithS(feat_dim=anchor.size(1), num_classes=2).to(cuda3)
            soft_ce = SoftCrossEntropy().to(cuda3)
            ce_loss = nn.CrossEntropyLoss().to(cuda3)
            kl_loss = nn.KLDivLoss(reduction='batchmean').to(cuda3)

            # Initialize optimizer
            # optimizer = optim.SGD(model.parameters(), lr=args.base_lr, momentum=args.momentum, weight_decay=args.weight_decay)
            # scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[args.decay_lr1, args.decay_lr2], gamma=0.1)
            optimizer_g = optim.SGD(model_g.parameters(), lr=learning_rate, momentum=args.momentum, weight_decay=args.weight_decay)
            scheduler_g = optim.lr_scheduler.MultiStepLR(optimizer_g, milestones=[args.decay_lr1, args.decay_lr2], gamma=0.1)

            # The main loop
            for epoch in range(local_epochs):
                local_model.train()
                model_g.train()
                local_model.is_train(True)
                tr_al, tr_na, tr_aa = [], [], []
                # Gradually assign higher confidence for the learned style information
                ratio = np.clip(args.adv_ratio * epoch / local_epochs, 0.0, args.adv_ratio)
                alpha = np.clip(args.adv_alpha * epoch / local_epochs, 0.0, args.adv_alpha)

                for idx, (x, y) in enumerate(clients_batched[client]): 
                    # initialization
                    x, y = x.to(cuda3), y.to(cuda3)
                    f, z = local_model(x)
                    basis = v_space.get_basis(f=f, weight=local_model.fc[0].weight.data)

                    # Generate adversarial examples
                    x_adv = pgd(model=local_model, images=x, labels=y, basis=basis, model_g=model_g, args=args)

                    # Generate representations
                    f_adv, z_adv = local_model(x_adv)
                    s_pre = get_s_pre(f, basis)
                    s_adv_pre = get_s_pre(f_adv, basis)

                    # Update model g, i.e., fitting the spurious correlation between Y and S
                    model_g.train()
                    model_g.is_update_cov(True)
                    z_s = model_g(s_pre.detach().clone(), y, ratio=ratio)
                    ce_g = ce_loss(z_s, y)
                    ce_g.backward()
                    optimizer_g.step()
                    model_g.zero_grad()

                    # Update model h, i.e., aligning the adversarial distribution with the natural distribution
                    # f-loss on the content information
                    if args.adv_mode == 'adam':
                        loss_adv = ce_loss(z_adv, y)
                        loss_c = loss_adv
                    else:
                        loss_nat = ce_loss(z, y)
                        loss_adv = kl_loss(F.log_softmax(z_adv, dim=1), F.softmax(z, dim=1))
                        loss_c = loss_nat / args.adv_beta + loss_adv

                    # f-loss on the style information
                    model_g.eval()
                    model_g.is_update_cov(False)
                    z_s = model_g(s_pre, y, ratio=ratio)
                    z_s_adv = model_g(s_adv_pre, y, ratio=ratio)
                    loss_s = soft_ce(z=z_s_adv, y=F.softmax(z_s, dim=1))

                    # total loss and backward
                    loss = args.adv_beta * loss_c + alpha * loss_s
                    loss.backward()
                    optimizer.step()
                    local_model.zero_grad()
                    model_g.zero_grad()  # remove the gradient generated from updating h

                    # Log
                    acc_nat = 100. * torch.max(z.data, 1)[1].eq(y).sum().cpu().item() / y.size(0)
                    acc_adv = 100. * torch.max(z_adv.data, 1)[1].eq(y).sum().cpu().item() / y.size(0)
                    acc_s = 100. * torch.max(z_s.data, 1)[1].eq(y).sum().cpu().item() / y.size(0)
                    acc_s_adv = 100. * torch.max(z_s_adv.data, 1)[1].eq(y).sum().cpu().item() / y.size(0)
                    if idx % args.step_train_log == 0 or idx == len(clients_batched[client]) - 1:
                        print('[E:{}/{},B:{}/{}], ce_adv={:.3f}, ce_g={:.3f}, ce_s_adv={:.3f}, '
                            'acc_nat={:.2f}, acc_adv={:.2f}, acc_s={:.2f}, acc_s_adv={:.2f}'.
                            format(epoch, local_epochs, idx, len(clients_batched[client]), loss_adv.item(), ce_g.item(),
                                    loss_s.item(), acc_nat, acc_adv, acc_s, acc_s_adv))

                    # Record
                    tr_al.append(loss_adv.item())
                    tr_na.append(acc_nat)
                    tr_aa.append(acc_adv)

                # scheduler.step(epoch=epoch)
                scheduler_g.step(epoch=local_epochs)
                if (args.decay_lr1 < epoch < args.decay_lr1 + args.test_step) or \
                        (args.decay_lr2 < epoch < args.decay_lr2 + args.test_step) or \
                        (epoch % args.test_step == 0) or (local_epochs - args.test_step < epoch):
                    # Evaluate the robustness
                    clean, fgsma, pgd20, cwa20 = model_eval(model=local_model)  # Here we do not use adaptive attacks

            if stoppingcriteria_local > loss:
                # print("Breaking epoch for:", client, " is ", epoch)
                break
            else:
                stoppingcriteria_local = loss
        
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
    # print("Client1:", client1acc)
    # print("Client2:", client2acc)
    # print("Client3:", client3acc)
    # print("Client4", client4acc)
    # testloss.append(global_loss.item())
    # print(testloss)
    #v43 is horizontal flip augmentation + original data
    #v44 is vertical flip augmentation
    #v51 train on topbottom flip augmentation+original data + test on normal data
    #v51,.. train on topbottom flip augmentation+original data on pretrained model best.pt + test on normal data
    np.save('./FLsahaj-resnet50-covid19-iid1A-causaldef.npy', GTA)
    # np.save('./FLsahaj-resnet50-covid19-iidc10A.npy', client1acc)
    # np.save('./FLsahaj-resnet50-covid19-iidc20A.npy', client2acc)
    # np.save('./FLsahaj-resnet50-covid19-iidc30A.npy', client3acc)
    # np.save('./FLsahaj-resnet50-covid19-iidc40A.npy', client4acc)

    # np.save('./FLsahaj-resnet50-covid19-iid-differentaug.trainloss0A.npy', trainloss)
    # np.save('./FLsahaj-resnet50-covid19-iid-differentaug.testloss0A.npy', testloss)

    # if global_acc > prevacc:
    #     torch.save(global_model.state_dict(),'./best_globalmodel_differentaug.pt')
    #     prevacc = global_acc

    if g_epoch < 30:
        stoppingcriteria_global.append(global_acc)
    else:
        if any(global_acc >= val for val in stoppingcriteria_global[25:30]):
            stoppingcriteria_global[len(stoppingcriteria_global)-1] = global_acc
        else:
            # print("Breaking global epoch is ", g_epoch)
            break

print('Federated learning process completed...ok')
print('--------------------------------')


