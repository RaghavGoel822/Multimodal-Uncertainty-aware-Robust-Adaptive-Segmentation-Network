
import torch
import torch.nn as nn
from models.layers import MCDropout3d
from models.muras_net import MURASNet

def test_dropout_layer():
    print("Testing MCDropout3d Layer directly...")
    drop = MCDropout3d(p=0.5)
    x = torch.ones(1, 1, 4, 4, 4)
    
    # Pass 1
    y1 = drop(x)
    # Pass 2
    y2 = drop(x)
    
    diff = (y1 - y2).abs().sum()
    print(f"Difference between two passes on same input: {diff.item()}")
    if diff.item() > 0:
        print("✅ Dropout is working.")
    else:
        print("❌ Dropout is NOT working (Deterministic).")

def test_full_model():
    print("\nTesting Full MURASNet Variance...")
    model = MURASNet()
    model.eval() # Important
    
    x = torch.randn(1, 4, 16, 16, 16)
    
    # Pass 1
    with torch.no_grad():
        out1 = model(x)
        probs1 = torch.softmax(out1, dim=1)
        
    # Pass 2
    with torch.no_grad():
        out2 = model(x)
        probs2 = torch.softmax(out2, dim=1)
        
    diff = (probs1 - probs2).abs().sum()
    print(f"Difference between two model passes: {diff.item()}")
    
    if diff.item() > 0:
        print("✅ Model produces stochastic outputs.")
    else:
        print("❌ Model outputs are deterministic (Variance = 0).")

if __name__ == "__main__":
    test_dropout_layer()
    test_full_model()
