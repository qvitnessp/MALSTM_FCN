import argparse

import numpy as np
import torch

from data import load_array, make_loader
from model import ALSTMFCN


def main():
    parser = argparse.ArgumentParser(description="Predict with a trained ALSTM-FCN-SE")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--x", required=True)
    parser.add_argument("--output", default="predictions.npz")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = ALSTMFCN(**checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    probabilities = []
    with torch.no_grad():
        for (x,) in make_loader(load_array(args.x), None, args.batch_size):
            probabilities.append(torch.softmax(model(x.to(device)), dim=1).cpu().numpy())
    probabilities = np.concatenate(probabilities)
    encoded = probabilities.argmax(axis=1)
    classes = np.asarray(checkpoint["classes"])
    np.savez(args.output, predictions=classes[encoded], probabilities=probabilities)
    print(f"Saved {len(encoded)} predictions to {args.output}")


if __name__ == "__main__":
    main()
