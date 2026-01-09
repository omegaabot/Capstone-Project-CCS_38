from train import SimpleClassifier
from torchview import draw_graph
import torch

# Create model
model = SimpleClassifier()
# Dummy input (batch=1, 3x224x224)
input_tensor = torch.zeros((1, 3, 224, 224))
# Draw architecture
graph = draw_graph(model, input_data=input_tensor, expand_nested=True)
graph.visual_graph.render("resnet18_architecture", format="png", cleanup=True)
print("✅ Saved ResNet-18 architecture diagram -> resnet18_architecture.png")
