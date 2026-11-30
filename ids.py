import numpy as np
import os
from pandas import read_csv

import scipy.interpolate, scipy.optimize
import warnings
import at 

poly_order = 15 # Order of polynomial fits
B_rho = - 1.5 / 0.299792458 # Beam rigidity in Tm including the sign of the electron charge
L = 0.05 # Length of ID multipole in lattice

def odd_polyfit(x, y, order):
    """
    Fit an odd polynomial of given order to (x, y),
    using scaling for numerical stability.

    Returns coefficients in np.polyval format (highest power first).
    """
    powers = np.arange(1, order+1, 2) # Odd powers smaller than order
    x = np.asarray(x)
    y = np.asarray(y)

    # Scale x 
    scale = np.max(np.abs(x))
    if scale == 0:
        raise ValueError("All x are zero.")
    x_scaled = x / scale

    # Least squares fit
    X = np.vstack([x_scaled**power for power in powers]).T
    c_scaled, *_ = np.linalg.lstsq(X, y, rcond=None)

    # Rescale
    p = np.zeros(order + 1)
    for power, c in zip(powers, c_scaled):
        p[order - power] = c / (scale**power)

    return p

""" Load kickmaps """
B_BLOCH = np.zeros((9, 16))
B_FINEST = np.zeros((10, 16))

gap_BLOCH = np.zeros(9)
gap_FINEST = np.zeros(10)

for ID, B_ID, gap_ID in [('BLOCH', B_BLOCH, gap_BLOCH), ('FINEST', B_FINEST, gap_FINEST)]:
    files = [file for file in os.listdir(f'kickmaps/{ID}') if 'normal' in file]
    files.sort()

    gap_ID[-1] = 150
    for i, file in enumerate(files):
        df = read_csv(f'data/kickmaps/{ID}/{file}', delimiter='\t', header=None)

        gap_ID[i] = int(file.split('_g')[1].split('mm')[0])
        x = 1e-3 * df.iloc[:, 0].values # mm to m
        B_int_y = 1e-4 * 1e-2 * df.iloc[:, 1].values # Gcm to Tm

        B_y = B_int_y / L # T
        B_y = B_y - B_y.mean() # There should not be a dipole moment
        
        p = odd_polyfit(x, B_y, poly_order)

        B_ID[i] = p[::-1]/B_rho

FINEST_interpolators = (poly_order+1)*[None]
BLOCH_interpolators = (poly_order+1)*[None]

# Create interpolators for each multipole order
for i in range(16):
    # Create interpolator
    FINEST_interpolators[i] = scipy.interpolate.PchipInterpolator(gap_FINEST, B_FINEST[:, i])
    BLOCH_interpolators[i] = scipy.interpolate.PchipInterpolator(gap_BLOCH, B_BLOCH[:, i])

def get_B(ID, gap):
    if ID == 'FINEST':
        gap_ID = gap_FINEST
        interpolators = FINEST_interpolators
    elif ID == 'BLOCH':
        gap_ID = gap_BLOCH
        interpolators = BLOCH_interpolators
    
    # Check ranges
    if np.min(gap) < gap_ID.min() or np.max(gap) > gap_ID.max():
        warnings.warn("Gap outside of interpolation range.", RuntimeWarning)

    if gap == gap_ID.max():
        return np.zeros(16) # Removes noise

    return np.array([interpolators[i](gap) for i in range(16)])

def get_B_eff(ID, gap, x_interp, keep_orders=[], slope_weight=1):
    B_ID = get_B(ID, gap)
    if (B_ID == 0).all():
        return np.zeros(4) 
    
    y_interp = np.polyval(B_ID[::-1], x_interp)
    yp_interp = np.polyval(np.polyder(B_ID[::-1]), x_interp)

    optimized_orders = [i for i in range(4) if i not in keep_orders]

    y_norm = y_interp.std()
    yp_norm = yp_interp.std()

    def loss(b0, b1, b2, b3):
        loss_y  = np.square(np.polyval([b3, b2, b1, b0], x_interp) - y_interp).sum()/y_norm**2
        loss_yp = np.square(np.polyval(np.polyder([b3, b2, b1, b0]), x_interp) - yp_interp).sum()/yp_norm**2
        return loss_y + slope_weight*loss_yp
    
    def wrapper(args):
        j = 0
        B = np.zeros(4)
        for i in range(4):
            if i in keep_orders:
                B[i] = B_ID[i]
            else:
                B[i] = args[j]
                j += 1
        return loss(*B)

    res = scipy.optimize.minimize(
        fun=lambda args: wrapper(args),
        x0=B_ID[optimized_orders]
        )

    B_res = np.copy(B_ID[0:4])
    B_res[optimized_orders] = res.x
    
    return B_res

def set_gap(ring, ID, gap, method='Full', x_interp=None):
    # Hanlde multiple IDs
    if hasattr(ID, '__iter__') and hasattr(gap, '__iter__') and len(ID) == len(gap):
        if method == 'Effective':
            raise ValueError("Multiple IDs cannot be set with method 'Effective'")
        for _ID, _gap in zip(ID, gap):
            set_gap(ring, _ID, _gap, method, x_interp)
        return

    i = int(ring.uint32_refpts(ID)[2])

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=at.AtWarning)

        if method == 'Full':
            
            ring[i].PolynomB = get_B(ID, gap)
            ring[i].PolynomA = np.zeros(poly_order+1)
            ring[i].MaxOrder = poly_order
        elif method == 'Truncated':
            ring[i].MaxOrder = 3
            ring[i].PolynomB = get_B(ID, gap)[0:4]
            ring[i].PolynomA = np.zeros(4)
        elif method == 'Effective': 
            ring[i].MaxOrder = 3
            ring[i].PolynomB = get_B_eff(ID, gap, x_interp)
            ring[i].PolynomA = np.zeros(4)