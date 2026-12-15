
import torch
import torch.nn as nn

class CannyNet(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(

            #first layer
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),

            #second layer
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),

            #third layer
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),

            #fourth layer
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(),

            #last layer
            nn.Conv2d(16, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        edge_logits = self.network(x)
        return edge_logits

if __name__ == "__main__":

    model = CannyNet()

    x = torch.randn(1, 1, 512, 512)

    output = model(x)

    edge_map = (output > 0).float()

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)
    print("Edge map shape:", edge_map.shape)
    print("Unique edge values:", torch.unique(edge_map))