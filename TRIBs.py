import numpy as np
import scipy
import at
from math import factorial
from copy import deepcopy
from warnings import warn

import utils

def hamiltonian(Jx, phix, d, alpha, F, chi, alpha_jj=[], F_60=0, F_120=0, mu_x=0):
    H = d*Jx + 1/2*alpha*Jx**2 + F*Jx**(3/2)*np.cos(3*(phix-mu_x) + chi)

    for j in range(1, len(alpha_jj)):
        H += alpha_jj[j]*Jx**j/j

    H += np.abs(F_60)*Jx**3*np.cos(6*(phix-mu_x) + np.angle(F_60))
    H += np.abs(F_120)*Jx**6*np.cos(12*(phix-mu_x) + np.angle(F_120))
    return H


def get_Jx(d, alpha, F):
    return 9*F**2/(16*alpha**2) * (1+np.sqrt(1-16*alpha*d / (9*F**2)))**2


def get_d_SFP(d, F, J_SFP):
    """
    For given d, F and J_SFP [m]
    """
    return -3/2*np.sqrt(3*F**2*J_SFP + 4*d*F*np.sqrt(J_SFP))


def get_d_SFP_param(d, alpha, F):
    J_SFP = get_Jx(d, alpha, F)
    return -3/2*np.sqrt(3*F**2*J_SFP + 4*d*F*np.sqrt(J_SFP))


def get_Jx_jacobian(d, alpha, F):
    dJx_dd = -1/alpha * (1+np.sqrt(1-16*alpha*d / (9*F**2))) / np.sqrt(1-16*alpha*d / (9*F**2))
    dJx_dalpha = (4*alpha*d*(np.sqrt(9 - (16*alpha*d)/F**2) + 9) - 9*F**2*(np.sqrt(9 - (16*alpha*d)/F**2) + 3))/(4*alpha**3*np.sqrt(9 - (16*alpha*d)/F**2))
    dJx_dF = (3*F*(np.sqrt(9 - (16*alpha*d)/F**2) + 3)**2)/(8*alpha**2*np.sqrt(9 - (16*alpha*d)/F**2))
    
    return np.array([dJx_dd, dJx_dalpha, dJx_dF])


def get_fixed_points(d, F, alpha, chi, mu_x=0.0, beta_x=None, alpha_x=None, full_output=False):
    if alpha != 0:
        J_ufp = 9*abs(F)**2/(16*alpha**2) * (1 - np.sqrt(1-16*alpha*d / (9*abs(F)**2)))**2 * np.ones(3)
        J_sfp = 9*abs(F)**2/(16*alpha**2) * (1 + np.sqrt(1-16*alpha*d / (9*abs(F)**2)))**2 * np.ones(3)
    else:
        J_sfp = np.nan * np.zeros(3)
        J_ufp = np.nan * np.zeros(3)

    if np.isfinite(J_sfp[0]):
        phi_sfp = np.array([0, 2, 4])*np.pi/3 - chi/3 + mu_x
        if alpha*d < 0:
            phi_ufp = np.array([1, 3, 5])*np.pi/3 - chi/3 + mu_x
        else:
            phi_ufp = np.array([0, 2, 4])*np.pi/3 - chi/3 + mu_x

        phi_sfp = utils.mod_2pi(phi_sfp)
        phi_ufp = utils.mod_2pi(phi_ufp)
    else:
        phi_sfp = np.nan * np.zeros(3)
        phi_ufp = np.nan * np.zeros(3)

    if beta_x is not None and alpha_x is not None:
        x_sfp, xp_sfp = utils.action_angle_inv(J_sfp, phi_sfp, beta_x, alpha_x)
        x_ufp, xp_ufp = utils.action_angle_inv(J_ufp, phi_ufp, beta_x, alpha_x)

    if full_output:
        if beta_x is not None and alpha_x is not None: return (x_sfp, xp_sfp), (x_ufp, xp_ufp)
        else: return (J_sfp, phi_sfp), (J_ufp, phi_ufp) 
    else:
        if beta_x is not None and alpha_x is not None: return x_sfp, xp_sfp
        else: return J_sfp, phi_sfp


# Fitting of parameters
def get_G1(j, k, beta_x, mu_x, s_fine, s):
    """
    Calculate the first order response vector G_jk00.
    """
    Gamma_fine = -1/(2**(j+k)*factorial(j)*factorial(k))*beta_x**((j+k)/2)*np.exp(1j*(j-k)*mu_x)
    G1_fine = scipy.integrate.cumulative_trapezoid(Gamma_fine, s_fine, initial=0)

    G1 = np.zeros((len(s))-1, dtype=complex)
    for i in range(len(s)-1):
        index_start = np.argmin(np.abs(s_fine - s[i]))
        index_end = np.argmin(np.abs(s_fine - s[i+1]))
        G1[i] = G1_fine[index_end] - G1_fine[index_start]

    return Gamma_fine, G1_fine, G1


def get_G2_A(Gamma_fine, G1_fine, G1, s_fine, s):
    """
    Calculate the second order response matrix G_A_jklm from first order terms.
    """
    G_A = np.tril(np.outer(G1.conj(), G1), k=-1)

    # Special case for diagonal entries
    for p in range(len(s)-1):
        index_start = np.argmin(np.abs(s_fine - s[p]))
        index_end = np.argmin(np.abs(s_fine - s[p+1]))
        # Take out the interval over element p
        Gamma_p = Gamma_fine[index_start:index_end+1]
        s_p = s_fine[index_start:index_end+1]
        G1_p = G1_fine[index_start:index_end+1] - G1_fine[index_start] # Integral from s_start to s

        G_A[p, p] = scipy.integrate.trapezoid(np.conjugate(Gamma_p) * G1_p, s_p)
    return G_A


def get_G2_B(G1, Qx):
    """
    Calculate the second order response matrix G_B_jklm from first order terms.
    """
    G2_B = np.real(np.outer(G1, np.conj(G1))) * np.imag(1 / (np.exp(-2j*np.pi*Qx)-1))
    G2_B = np.tril(G2_B) * (2 - np.eye(G2_B.shape[0])) # Convert to lower triangular matrix
    return G2_B


def get_G1_xi(beta_x, beta_y, eta_x, s_fine, s):
    """
    Calculate the first order response vectors G_xi_x and G_xi_y.
    """
    G_xi_x_fine = scipy.integrate.cumulative_trapezoid(1/(4*np.pi)* eta_x * beta_x, s_fine, initial=0)
    G_xi_y_fine = scipy.integrate.cumulative_trapezoid(-1/(4*np.pi)* eta_x * beta_y, s_fine, initial=0)

    G_xi_x = np.zeros((len(s)-1))
    G_xi_y = np.zeros((len(s)-1))
    for i in range(len(s)-1):
        index_start = np.argmin(np.abs(s_fine - s[i]))
        index_end = np.argmin(np.abs(s_fine - s[i+1]))
        G_xi_x[i] = G_xi_x_fine[index_end] - G_xi_x_fine[index_start]
        G_xi_y[i] = G_xi_y_fine[index_end] - G_xi_y_fine[index_start]

    return np.array([G_xi_x, G_xi_y])


class ParameterResponse:
    """
    Small class containing the response matrices for TRIBs parameter calculations, assuming the linear optics is unchanged. 

    G2_alpha  : second order response of alpha in k2 (sextupole strenght), 
    G1_F      : first order response of F in k2 (sextupole strenght), 
    G1_xi     : first order response of [xi_x, xi_y] in k2 (sextupole strenght), 
    G1_alpha  : first order response of alpha in k3 (octupole strenght).

    higher_order_multipoles : if true, the attributes also include:
    G1_alpha_jj             : first order response of alpha_i in k4, k4, k5, ... k15,
    G1_F_60                 : first order response of F_6000 in k5,
    G1_F_120                : first order response of F_12000 in k11.
    """

    def __init__(self, ring: at.Lattice, higher_order_multipoles: bool=False):
        self.ring = ring

        s = ring.get_s_pos()

        """ Subdivide into finer lattice for accurate integration. """
        ring_fine = utils.subdivide(ring, n=10, epsilon=0)
        s_fine = ring_fine.get_s_pos()

        """ Linear optics """
        elemdata = at.linopt4(ring_fine, refpts=at.All)[2]
        beta_x, beta_y = elemdata.beta.T
        elemdata.beta[:,0], elemdata.mu[:,0]
        mu_x, eta_x = elemdata.mu[:,0], elemdata.dispersion[:,0]
        Qx = mu_x[-1] / (2*np.pi)

        """ Low order multipoles """
        Gamma_2100_fine, G1_2100_fine, G1_2100 = get_G1(2, 1, beta_x, mu_x, s_fine, s)
        Gamma_3000_fine, G1_3000_fine, G1_3000 = get_G1(3, 0, beta_x, mu_x, s_fine, s)
        _,               _,            G1_2200 = get_G1(2, 2, beta_x, mu_x, s_fine, s)

        # Second order term (A and B)
        G2_2100_A = get_G2_A(Gamma_2100_fine, G1_2100_fine, G1_2100, s_fine, s)
        G2_3000_A = get_G2_A(Gamma_3000_fine, G1_3000_fine, G1_3000, s_fine, s)
        G2_2100_B = np.real(np.outer(G1_2100, np.conj(G1_2100))) * np.imag(1 / (np.exp(-2j*np.pi*Qx)-1))
        G2_2100_B = np.tril(G2_2100_B) * (2 - np.eye(G2_2100_B.shape[0])) # Convert to lower triangular matrix
        G2_2200 = np.imag(-6*(3*G2_3000_A + G2_2100_A)) + 6*G2_2100_B

        # Convert to TRIBs parameters
        self.G2_alpha = - 4/np.pi * G2_2200 
        self.G1_F = - 2**(3/2)/np.pi * G1_3000 
        self.G1_alpha = - 4/np.pi * np.real(G1_2200)

        # Chromaticity contribution from sextupoles only
        self.G1_xi = get_G1_xi(beta_x, beta_y, eta_x, s_fine, s)

        """ Higher order multiples (optional) """
        self.higer_order_multipoles = higher_order_multipoles
        if higher_order_multipoles:
            # Detuning terms
            self.G1_alpha_jj = np.zeros((9, *G1_2200.shape))
            for j in range(3, 9):
                _, _, G1_jj00  = get_G1(j, j, beta_x, mu_x, s_fine, s)
                self.G1_alpha_jj[j] = - j * 2**j / (2*np.pi) * np.real(G1_jj00)

            # Angle-dependent terms
            _,  _, G1_6000  = get_G1(6, 0, beta_x, mu_x, s_fine, s)
            _,  _, G1_12000 = get_G1(12, 0, beta_x, mu_x, s_fine, s)
            self.G1_F_60 = -2**3 / np.pi * G1_6000
            self.G1_F_120 = -2**6 / np.pi * G1_12000

    def get_params(self, ring=None, k2=None, return_xi=False, F_complex=False):
        """

        """
        if ring is None:
            ring = self.ring
        if k2 is None:
            k2 = utils.get_kn(ring, 2)
        k3 = utils.get_kn(ring, 3)

        """ Start adding parameters to results. """
        results = []

        d = ring.get_tune()[0] - 1/3
        results.append(d)

        alpha = k2 @ self.G2_alpha @ k2 + self.G1_alpha @ k3
        results.append(alpha)

        F = self.G1_F @ k2
        if F_complex:
            results.append(F)
        else:
            results.extend([np.abs(F), np.angle(F)])

        if return_xi:
            xi_x, xi_y = self.G1_xi @ k2
            results.extend([xi_x, xi_y])

        if self.higer_order_multipoles:
            alpha_jj = np.zeros(len(self.G1_alpha_jj))
            for j in range(3, len(self.G1_alpha_jj)):
                kn = utils.get_kn(ring, 2*j-1)
                alpha_jj[j] = self.G1_alpha_jj[j] @ kn

            F_60 = self.G1_F_60 @ utils.get_kn(ring, 5)
            F_120 = self.G1_F_120 @ utils.get_kn(ring, 11)

            results.extend([alpha_jj, F_60, F_120])

        return tuple(results)

    def get_Jacobian(self):
        """
            Returns a Jacobian matrix J(k2). 
            Element (i, j) is given by del f_i / del k2_fam[j], where f_0 = alpha, f_1 = F (complex valued) and f_2 = xi. 
        """
        A_fam = utils.get_A_fam(self.ring)
        J_k2 = np.array([self.G2_alpha[p, :] + self.G2_alpha[:, p] for p in range(len(self.G2_alpha))])

        def J(k2, index=np.array([], int)):
            j = np.vstack([J_k2 @ k2, self.G1_F, self.G1_xi]) @ A_fam.T
            j[:, index] = 0
            return j

        return J

def fit_params(ring : at.Lattice, response : ParameterResponse, alpha : float, F : float, chi : float, xi=None, inplace=True, excluded=np.arange(2, 26), limits=False):
    """
    Iteratively adjusts sextupole families to fit parameters F, alpha and chi while keeping chromaticities constant using the Newton-raphson method.

    Parameters
    ----------
    ring : at.Lattice
        Ring to be fitted
    response
        Response matricies for TRIBs parameter
    F : float
        Target |F| value
    alpha : float
        Target alpha value
    chi : float
        Target chi value
    xi : (float, float) or None
        Target xi_x and xi_y values. If None, keep them constant. 
    inplace : bool
        If true, modify ring inplace, otherwise return a new lattice
    excluded : np.array
        Sextupole families excluded from the optimization. SCo are excluded by default.
    """

    excluded = np.asarray(excluded, int)

    # Limits on k2 for each family
    #                            sdo,    sdi,          sco,          sci
    k2_fam_max = 2*np.array([      0,      0] + 24*[+21.48] + 12*[+14.19])
    k2_fam_min = 2*np.array([-113.35, -82.96] + 24*[-21.48] + 12*[-14.19])

    if inplace == False:
        ring = deepcopy(ring)

    A_fam = utils.get_A_fam(ring)
    k2_0 = utils.get_kn(ring, 2)
    J = response.get_Jacobian()

    # Calculate goal sextupole contribution to chromaticity
    xi_0 = np.array(response.get_params(ring, return_xi=True)[4:6])
    
    if xi is not None:
        # Adjust the goal sextupole contribtion based on the desired chromaticiy xi
        delta_xi = np.asanyarray(xi) - at.get_chrom(ring) # The desired change in chromaticity 
        xi_0 += delta_xi 

    F_complex = F*np.exp(1j*chi)
    param_target_real = np.array([alpha, F_complex.real, F_complex.imag, *xi_0])

    """ Iterate the Newton method, making sure all sextupole strengths are within limits. """
    full_k2 = lambda dk2_fam: k2_0 + utils.to_k2(A_fam, dk2_fam) # Helper function to convert from relative to absolute k2 values

    def Newton_Raphson(k2_0, tol=1e-6, max_iter=50):
        """
        Helper function to solve for sextupole corrections using Newton-Raphson. Separates the real and imaginary parts of the complex F parameter.
        """
        dk2_fam = np.zeros(38)

        for _ in range(max_iter):
            param = response.get_params(k2=full_k2(dk2_fam), F_complex=True, return_xi=True)[1:5]
            param_real = np.array([param[0], param[1].real, param[1].imag, param[2], param[3]])

            residual = param_target_real - param_real
            if np.linalg.norm(residual) < tol: break
            
            Jx = J(k2_0 + utils.to_k2(A_fam, dk2_fam), excluded)
            J_real = np.vstack([Jx[0].real, Jx[1].real, Jx[1].imag, Jx[2].real, Jx[3].real])

            dk2_fam += scipy.linalg.lstsq(J_real, residual)[0]

        return dk2_fam

    while len(excluded) <= 38:
        dk2_fam = Newton_Raphson(k2_0)

        if not limits:
            break

        # Check which families are outside the limits
        index_max = np.arange(38)[utils.to_k2_fam(A_fam, full_k2(dk2_fam)) > k2_fam_max]
        index_min = np.arange(38)[utils.to_k2_fam(A_fam, full_k2(dk2_fam)) < k2_fam_min]

        # If none are outside the limits, we are done
        if len(index_max) + len(index_min) == 0:
            break

        # If not, include the limited families in k2_0
        for i in index_max:
            k2_0[A_fam[i]] = k2_fam_max[i]
        for i in index_min:
            k2_0[A_fam[i]] = k2_fam_min[i]

        # Exclude limited families from the optimization, then run again
        excluded = np.unique(np.hstack([excluded, index_min, index_max]))

    if len(excluded) == 37:
        warn("Solution likely not found!", RuntimeWarning)
        
    utils.set_k2(ring, full_k2(dk2_fam))
    if inplace == False:
        return ring