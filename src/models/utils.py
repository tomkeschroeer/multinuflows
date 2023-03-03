import numpy as np


def rot_scal_matrix(inpt=np.ndarray) -> np.ndarray:
    """Returns a 2D rotation-scale matrix that would transform input to (1,
    0)"""
    x = inpt[0]
    y = inpt[1]
    return np.array([[x, -y], [y, x]]) / (inpt**2).sum()
