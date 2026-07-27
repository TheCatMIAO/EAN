import torch.nn as nn
from src.core.registry import LOSSES

# ==========================================

# ==========================================



LOSSES.register("MSE")(nn.MSELoss)



LOSSES.register("L1")(nn.L1Loss)

# Huber Loss / Smooth L1


LOSSES.register("Huber")(nn.HuberLoss)
LOSSES.register("SmoothL1")(nn.SmoothL1Loss)

# ==========================================

# ==========================================





LOSSES.register("BCEWithLogits")(nn.BCEWithLogitsLoss)



LOSSES.register("BCE")(nn.BCELoss)




LOSSES.register("CrossEntropy")(nn.CrossEntropyLoss)



LOSSES.register("KLDiv")(nn.KLDivLoss)
