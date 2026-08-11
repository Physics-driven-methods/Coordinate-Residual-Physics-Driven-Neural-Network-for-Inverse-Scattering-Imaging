import numpy as np
import torch
from scipy.io import savemat


def predict_epsilon(model):
    model.eval()

    with torch.no_grad():
        prediction = model(model.make_zero_input())
        epsilon_real = (prediction[0, 0].detach().cpu().numpy() + 1.0)
        epsilon_imag = (prediction[0, 1].detach().cpu().numpy())

    return epsilon_real, epsilon_imag


def save_checkpoint(model, optimizer, epoch, path):
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        path,
    )


def save_results_to_mat(model, training_time, save_path):
    """Save the reconstruction result and total training time."""
    epsilon_real, epsilon_imag = predict_epsilon(model)

    savemat(
        save_path,
        {
            "epsilon_real": epsilon_real.astype(np.float64),
            "epsilon_imag": epsilon_imag.astype(np.float64),
            "training_time_seconds": np.array(
                [[training_time]],
                dtype=np.float64,
            ),
        },
        do_compression=True,
    )

    print(f"MAT result saved to: {save_path}")
