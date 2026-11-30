import numpy as np
import scipy
import at
import naif
from math import factorial
import sys
import os
from contextlib import contextmanager

@contextmanager
def mute():
    """Context manager to temporarily mute print output."""
    original_stdout = sys.stdout
    sys.stdout = open(os.devnull, 'w')
    try:
        yield
    finally:
        sys.stdout.close()
        sys.stdout = original_stdout


def fit_tune(ring, Qx, Qy, scale_dipoles=False):
    """
    Fits the tune of the lattice using B and sqfo. 
    Makes sure to adjust the sextupole strength proportionally.
    """
    K_0 = ring.get_elements('sqfo')[0].PolynomB[1] # Before 

    # Scaling means all SQFO are scaled by the same amount
    with mute():
        at.fit_tune(ring, 'B', 'sqfo', (Qx, Qy), scaling=True) 

    K_1 = ring.get_elements('sqfo')[0].PolynomB[1] # After

    # Scale sextupole strength (and dipole strength?) by same amount
    for i, element in enumerate(ring.get_elements('sqfo')):
        element.PolynomB[2] *= K_1/K_0
        if scale_dipoles: element.PolynomB[0] *= K_1/K_0


def action_angle(u, up, beta_u, alpha_u, u_std=None, up_std=None):
    """Convert (u, up) of shape (N,) to (Ju, psiu) of shape (N, M) 
    given beta_u, alpha_u of shape (M,)"""
    u = np.atleast_1d(u)[None, :]
    up = np.atleast_1d(up)[None, :]
    beta_u = np.atleast_1d(beta_u)[:, None]
    alpha_u = np.atleast_1d(alpha_u)[:, None]

    gamma_u = (1 + alpha_u**2) / beta_u

    Ju = 0.5 * (gamma_u * u**2 + 2 * alpha_u * u * up + beta_u * up**2)
    psiu = np.arctan2(-alpha_u * u - beta_u * up, u)                    

    if u_std is None and up_std is None:
        return np.squeeze(Ju), np.squeeze(psiu)
    else:
        # Partial derivatives for Ju = 0.5*(gamma*u^2 + 2*alpha*u*up + beta*up^2)
        dJu_du = gamma_u*u + alpha_u*up
        dJu_dup = beta_u*up + alpha_u*u

        # Precompute intermediate quantities
        y = -alpha_u * u - beta_u * up
        r_sq = u**2 + y**2 # Distance squared from (u, -alpha_u * u - beta_u * up) to the origin
        dpsi_du = (beta_u * up) / r_sq
        dpsi_dup = (-beta_u * u) / r_sq

        # Error on Ju and  psiu (independent errors)
        psiu_std = np.sqrt((dpsi_du * u_std)**2 + (dpsi_dup * up_std)**2)
        Ju_std = np.sqrt((dJu_du * u_std)**2 + (dJu_dup * up_std)**2)

        return np.squeeze(Ju), np.squeeze(psiu), np.squeeze(Ju_std), np.squeeze(psiu_std)


def action_angle_inv(Ju, psiu, beta_u, alpha_u, mu_u=0):
    """
    Convert (Ju, psiu) of shape (N,) to (u, up) of shape (N, M) given beta_u, alpha_u and optionally mu_u (all shape (M,)).
    If mu_u is supplied, (Ju, psiu) is assumed to be given at s = 0, and mu is added to psiu. 
    """
    Ju = np.atleast_1d(Ju)[:, None]        # (N, 1)
    psiu = np.atleast_1d(psiu)[:, None]    # (N, 1)
    beta_u = np.atleast_1d(beta_u)[None, :]   # (1, M)
    alpha_u = np.atleast_1d(alpha_u)[None, :] # (1, M)
    mu_u = np.atleast_1d(mu_u)[None, :]   # (1, M)

    u = np.sqrt(2 * Ju * beta_u) * np.cos(psiu + mu_u)  # (N, M)
    up = -np.sqrt(2 * Ju / beta_u) * (alpha_u * np.cos(psiu + mu_u) + np.sin(psiu + mu_u))  # (N, M)

    return np.squeeze(u), np.squeeze(up)


def mod_2pi(theta, cut=-np.pi):
    """Convert an angle in radians to an angle in the interval [cut, cut+2*pi)."""
    return (theta-cut)%(2*np.pi)+cut


def fit_chi(psix, mu=0):
    """Estimate chi."""
    psix_s0 = mod_2pi(psix - mu)

    # Find a cut that is as far away from any datapoint as possible
    theta = np.linspace(-np.pi/3, np.pi/3, 100)
    closest = np.array([np.min(np.abs(psix_s0-theta[i])) for i in range(100)])
    cut = -3*theta[np.argmax(closest)]

    chi_individual = mod_2pi(-3*psix_s0, cut)

    return mod_2pi(chi_individual.mean()), chi_individual.std(ddof=1)


def subdivide(ring, n=10, epsilon=1e-10, filter=lambda e: True):
    """Subdivide all element for integration in n parts, with an additional small slice at the start and end"""
    if epsilon > 0:
        partitions = [epsilon] + n*[1/n] + [epsilon]
        partitions[1] -= epsilon; partitions[-2] -= epsilon
    else:
        partitions = n*[1/n]

    ring_fine = []
    for element in ring:
        if isinstance(element, at.LongElement) and element.Length > 0 and filter(element):
            ring_fine.extend(element.divide(partitions))
        else:
            ring_fine.append(element)

    return at.Lattice(ring_fine)

    
def get_orbit_tune(ring, x0, xp0, y0=0, yp0=0, full=False, n_turns=100, delta=1e-6, decimate=10):
    r_in0 = np.array([[x0, xp0, y0, yp0, 0, 0]], float).T
    r_in = r_in0 + delta*np.array([[1, 1, 1, 1, 0, 0]]).T

    refpts=np.arange(0, len(ring), decimate)

    r_out0 = at.lattice_pass(ring, r_in0, n_turns, refpts=refpts)
    r_out = at.lattice_pass(ring, r_in, n_turns, refpts=refpts)

    dr_out = r_out0-r_out

    s = np.hstack([ring.get_s_pos(refpts)/96 + turn for turn in range(n_turns)])
    x = dr_out[0].T.flatten()
    xp = dr_out[1].T.flatten()
    y = dr_out[2].T.flatten()
    yp = dr_out[3].T.flatten()

    omega_x, amplitude_x = naif.find_peak_freqs(x + 1j*xp, s)
    omega_y, amplitude_y = naif.find_peak_freqs(y + 1j*yp, s)
    Qx = np.abs(omega_x)/(2*np.pi)
    Qy = np.abs(omega_y)/(2*np.pi)

    if not full:
        Qx = Qx - int(Qx)
        Qy = Qy - int(Qy)

    return Qx, Qy


def get_fixed_points_tracking(ring, refpts=0, guess=[-5e-3, 0], include_y=False):
    if type(refpts) == int:
        refpts=[refpts, refpts+len(ring), refpts+2*len(ring)]

    guess = [*guess, 0, 0, 0, 0, 0, 0][0:6] # The first elements are taken from the guess, the rest are zeroes

    sfp = at.find_orbit4(ring*3, guess=guess, refpts=refpts)[1]

    if refpts == at.All:
        sfp = sfp[:-1]

    x = np.squeeze(np.array(sfp[:, 0].reshape(3, -1).T))
    xp = np.squeeze(np.array(sfp[:, 1].reshape(3, -1).T))
    y = np.squeeze(np.array(sfp[:, 2].reshape(3, -1).T))
    yp = np.squeeze(np.array(sfp[:, 3].reshape(3, -1).T))
    
    if include_y:
        return x, xp, y, yp
    else:
        return x, xp


def get_kn(ring, n, endpoint=False):
    """ Get elementwise kn of a given lattice. If endpoint is True, len(kn) = len(ring)+1 and kn[-1] = kn[0]. """
    kn = np.array([factorial(n)*element.PolynomB[n] if hasattr(element, 'PolynomB') and len(element.PolynomB) > n else 0.0 for element in ring])

    if endpoint:
        return np.hstack([kn, kn[0]])
    else:
        return kn


def get_A_fam(ring : at.Lattice):
    """
        Returns a matrix A_fam that gives the elment indecies of each sextupole family / group. N
        Note: The current implementation of this function is specific to the MAX IV 1.5 GeV ring.

        Parameters
        ----------
        ring : at.Lattice
            Ring to create A_fam for

        Returns
        -------
        A_fam : numpy.ndarray
            2D array where row i corresponds to a boolean index of the sextupoles corresponding to family / group i. 
            The families are ordered sdo, sdi, sco [1-24], sci [1-12].
    """
    A_fam = np.zeros((38, len(ring)), bool)
    A_fam[0] = ring.get_bool_index('sdo', endpoint=False)
    A_fam[1] = ring.get_bool_index('sdi', endpoint=False)

    index_sco = ring.get_uint32_index('sco', endpoint=False)
    for i in range(24):
        index_start = i*len(index_sco)//24
        index_end = (i+1)*len(index_sco)//24
        A_fam[i+2, index_sco[index_start:index_end]] = 1

    index_sci = ring.get_uint32_index('sci', endpoint=False)
    for i in range(12):
        index_start = i*len(index_sci)//12
        index_end = (i+1)*len(index_sci)//12
        A_fam[i+26, index_sci[index_start:index_end]] = 1
    return A_fam


def set_k2(ring, k2):
    """ Set the elementwise k2 of a given lattice. """
    nonzero = (k2 != 0)
    for element, k2_element in zip(ring[nonzero], k2[nonzero]):
        element.PolynomB[2] = k2_element/2


def to_k2(A_fam, k2_fam):
    """ Convert k2_fam to elementwise k2. """
    return A_fam.T @ k2_fam


def to_k2_fam(A_fam, k2):
    """ Convert elementwise k2 to k2_fam. """
    k2_fam_mean = np.array([k2[A_fam[i]].mean() for i in range(38)])
    k2_fam_std = np.array([k2[A_fam[i]].std() for i in range(38)])

    tol = 1e-10 # Aviod warnings due to floating point errors
    if (k2_fam_std > tol).any():
        print(f'Warning: Not all family elements have equal k2. std(k2_fam) = {k2_fam_std}')
    
    return k2_fam_mean

    
def get_k2_fam(ring):
    """ Get k2_fam of a given lattice. """
    A_fam = get_A_fam(ring)
    return to_k2_fam(A_fam, get_kn(ring, 2))


def set_k2_fam(ring, k2_fam):
    """ Set the k2_fam of a given lattice. """
    A_fam = get_A_fam(ring)

    # Loop over families
    for fam in range(38):
        index = np.nonzero(A_fam[fam])[0] # element indices for this family
        for j in index:
            ring[j].PolynomB[2] = k2_fam[fam]/2