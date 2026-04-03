import torch
t = torch.tensor([1.0, 2.0]).cuda()  # actual CUDA operation
print(t * 2)