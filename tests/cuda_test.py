import torch
print(torch.cuda.is_available())  # Should be True if GPU is set up
print(torch.cuda.get_device_name(0))  # Should show your GPU

from transformers import AutoModel
from datasets import load_dataset
import evaluate
print("All imports OK")