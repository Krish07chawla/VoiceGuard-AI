from eval_full_dataset import stft_abs
import torch
def compute_spectra_stft_gpu(b, win400, win160):
    b_pre = torch.cat([b[:, :1], b[:, 1:] - 0.97 * b[:, :-1]], dim=1)
    S1 = stft_abs(b_pre,512,160,400,win400)
    S1_log = torch.log(S1[:, :256, :] + 1e-5).view(b.size(0), 64, 4, -1).mean(dim=2)
    S1_fcmvn = S1_log - S1_log.mean(dim=1, keepdim=True)
    dS1 = S1_fcmvn[:, :, 1:] - S1_fcmvn[:, :, :-1]
    S2 = stft_abs(b_pre,256,80,160,win160)
    S2_log = torch.log(S2[:, :128, :] + 1e-5).view(b.size(0), 32, 4, -1).mean(dim=2)
    S2_fcmvn = S2_log - S2_log.mean(dim=1, keepdim=True)
    dS2 = S2_fcmvn[:, :, 1:] - S2_fcmvn[:, :, :-1]
    return torch.cat([
        S1_fcmvn.mean(dim=-1),
        S1_fcmvn.std(dim=-1),
        torch.log(dS1.std(dim=-1) + 1e-4),
        S2_fcmvn.std(dim=-1),
        torch.log(dS2.std(dim=-1) + 1e-4),
    ], dim=1).clamp(-20.0, 20.0)

