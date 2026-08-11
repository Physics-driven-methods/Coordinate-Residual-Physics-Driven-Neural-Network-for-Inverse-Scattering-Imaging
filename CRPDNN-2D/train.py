import time
import matplotlib.pyplot as plt
import torch
from config import (CHECKPOINT_PATH, RESULT_PATH, device, lr, steps)
from data_loader import dataLoader
from io_utils import save_checkpoint, save_results_to_mat
from network import CoordResidualPDNN2D


torch.set_default_dtype(torch.float32)


def train_model():
    torch.manual_seed(12)

    print(device)

    if device.type == "cuda":
        print(torch.cuda.get_device_name())

    batch_label = next(iter(dataLoader))

    model = CoordResidualPDNN2D().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    current_lr = lr
    losses = []

    if device.type == "cuda":
        torch.cuda.synchronize()

    start_time = time.time()
    interrupted = False

    try:
        for epoch in range(1, steps + 1):
            model.train()

            optimizer.zero_grad()
            loss = model.loss(batch_label)
            loss.backward()
            optimizer.step()

            losses.append(float(loss.detach().cpu()))

            if epoch % 150 == 0:
                current_lr *= 0.5

                for param_group in optimizer.param_groups:
                    param_group["lr"] = current_lr

    except KeyboardInterrupt:
        interrupted = True
        completed_epochs = len(losses)

        print("\nTraining interrupted. " "Saving current model state...")

        save_checkpoint(model, optimizer, completed_epochs, "./interrupted_model.pth")

        print(f"Model state saved at epoch " f"{completed_epochs}.")

    if not interrupted:
        save_checkpoint(
            model,
            optimizer,
            steps,
            CHECKPOINT_PATH,
        )

    if device.type == "cuda":
        torch.cuda.synchronize()

    training_time = time.time() - start_time

    print(f"Training Time: " f"{training_time:.6f} seconds")

    save_results_to_mat(
        model=model,
        training_time=training_time,
        save_path=RESULT_PATH,
    )

    plt.plot(range(1, len(losses) + 1), losses)
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Loss Curve of demo Training")
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    train_model()
