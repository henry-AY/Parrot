import torch

def compute_mmd(x, y, kernal='rbf'):
    # x: Real traces [Batch, Seq_Len]
    # y: Synthetic traces [Batch, Seq_Len]
    
    xx = torch.matmul(x, x.t())
    yy = torch.matmul(y, y.t())
    xy = torch.matmul(x, y.t())

    # Calculate the 'distance' in a feature space
    rx = (xx.diag().unsqueeze(0).expand_as(xx))
    ry = (yy.diag().unsqueeze(0).expand_as(yy))
    
    # RBF Kernel
    dxx = rx.t() + rx - 2. * xx
    dyy = ry.t() + ry - 2. * yy
    dxy = rx.t() + ry - 2. * xy
    
    XX = torch.exp(-0.5 * dxx).mean()
    YY = torch.exp(-0.5 * dyy).mean()
    XY = torch.exp(-0.5 * dxy).mean()
    
    return XX + YY - 2. * XY