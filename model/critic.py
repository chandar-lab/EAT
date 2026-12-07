import torch
import torch.nn as nn
import torch.nn.functional as F

class Critic(nn.Module):
   def __init__(self, input_dimension):
       super(Critic, self).__init__()
       self.layer = torch.nn.Linear(input_dimension,1)

   def forward(self, x):
       x = self.layer(x)  
       return F.relu(x)
