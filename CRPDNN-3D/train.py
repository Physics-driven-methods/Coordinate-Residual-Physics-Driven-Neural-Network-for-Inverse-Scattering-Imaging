import time
import torch
import torch.optim as optim
from readPara import *
import scipy.io as sio
from setup import device, EincGrid, Kmeas, rxCpl, kernels
from forward import compute_scattered_data_for_all_sources_torch
from network import ContrastResNet3D, make_coord_features
from losses import tv_charbonnier_abs_3d


x_in = torch.cat([torch.zeros((1, 2, M, M, M), dtype=torch.float32, device=device), make_coord_features(M, device)], dim=1).contiguous()

model = ContrastResNet3D(in_channels=x_in.shape[1], width=48).to(device)

optimizer = optim.Adam(model.parameters(), lr=1e-3)

scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=150, gamma=0.5)

warmup_epochs = 30

rho_tv = 0.02
rho_bound = 0.05

eps_reg = 1e-8
bound_tol = 1e-8

x0_cache = None

if torch.cuda.is_available():
    torch.cuda.synchronize()

start_time = time.time()

for epoch in range(num_epochs):
    optimizer.zero_grad()

    if epoch < 50:
        tolFwd = 1e-3
    elif epoch < 100:
        tolFwd = 1e-4
    else:
        tolFwd = 1e-5

    raw = model(x_in)
    reChi = raw[0, 0]
    imChi = raw[0, 1]
    chi = torch.complex(reChi, imChi)

    Kpred, x0_cache = compute_scattered_data_for_all_sources_torch(chi, EincGrid, kernels, rxCpl, M, tolFwd, maxFwdIter, x0_list=x0_cache)

    loss_data = torch.sum(torch.abs(Kpred - Kmeas) ** 2) / (torch.sum(torch.abs(Kmeas) ** 2) + 1e-12)

    loss_tv = tv_charbonnier_abs_3d(reChi, imChi)
    loss_bound = torch.relu(-reChi).mean()

    # adaptive scale-balanced weights without EMA
    if epoch < warmup_epochs:
        lambda_tv_eff = torch.tensor(0.0, dtype=torch.float32, device=device)
        lambda_bound_eff = torch.tensor(0.0, dtype=torch.float32, device=device)
    else:
        loss_data_ref = loss_data.detach()

        lambda_tv_eff = rho_tv * loss_data_ref / (loss_tv.detach() + eps_reg)

        if loss_bound.detach().item() > bound_tol:
            lambda_bound_eff = rho_bound * loss_data_ref / (loss_bound.detach() + eps_reg)
        else:
            lambda_bound_eff = torch.tensor(0.0, dtype=torch.float32, device=device)

    # final objective
    loss = loss_data + lambda_tv_eff * loss_tv + lambda_bound_eff * loss_bound

    loss.backward()
    optimizer.step()
    scheduler.step()

end_time = time.time()
training_time = end_time - start_time
print(f"Training Time: {training_time} seconds")

# ============================================================
# save model
# ============================================================

with torch.no_grad():
    raw_final = model(x_in)
    reChi_final = raw_final[0, 0]
    imChi_final = raw_final[0, 1]
    chi_final = torch.complex(reChi_final, imChi_final)
    ep_final = chi_final + 1

torch.save({
    'epoch': num_epochs,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'scheduler_state_dict': scheduler.state_dict(),
    'final_loss': loss.item(),
    'lr': optimizer.param_groups[0]['lr'],
    'M': M,
}, './demo.pth')

print('Checkpoint saved to ./demo.pth')

sio.savemat('./demo.mat', {
    'ep_real': ep_final.real.detach().cpu().numpy(),
    'ep_imag': ep_final.imag.detach().cpu().numpy(),
    'training_time': training_time
})

print('Training finished.')
