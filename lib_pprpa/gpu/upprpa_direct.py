"""Direct solver for unrestricted particle-particle random phase approximation, on one GPU.

GPU version of lib_pprpa.upprpa_direct. The ppRPA matrix of each subspace is diagonalized with
lib_pprpa.gpu.pprpa_direct.eig_pprpa, which needs it to be positive definite.

Density-fitting integrals of both spins are computed on the GPU with gpu4pyscf, as in
lib_pprpa.gpu.pprpa_direct: DF for molecules (UppRPA_direct) and GDF for Gamma-point supercells
(UppRPA_direct_gamma).
"""
import cupy as cp
import numpy

from pyscf.pbc.df.df_ao2mo import warn_pbc2d_eri

from gpu4pyscf.lib.cutensor import contract

from lib_pprpa import upprpa_direct as upprpa_direct_cpu
from lib_pprpa.gpu import pprpa_direct as pprpa_direct_gpu
from lib_pprpa.gpu.pprpa_direct import diagonalize_pprpa_triplet, eig_pprpa
from lib_pprpa.pprpa_util import get_chemical_potential, start_clock, stop_clock, print_citation


def diagonalize_pprpa_subspace_same_spin(nocc, mo_energy, Lpq, mu=None):
    """Diagonalize ppRPA matrix in subspace (alpha alpha, alpha, alpha)
    or (beta beta, beta beta) on the GPU.

    See function `lib_pprpa.gpu.pprpa_direct.diagonalize_pprpa_triplet`.

    """
    exci, xy, ec = diagonalize_pprpa_triplet(nocc, mo_energy, Lpq, mu=mu)

    return exci, xy, ec/3.0


def diagonalize_pprpa_subspace_diff_spin(nocc, mo_energy, Lpq, mu=None):
    """Diagonalize ppRPA matrix in subspace (alpha beta, alpha, beta) on the GPU.

    Reference:
    [1] https://doi.org/10.1063/1.4828728 (equation 14)

    Args:
        nocc(tuple of int): number of occupied orbitals, (nalpha, nbeta).
        mo_energy (list of double array): orbital energies.
        Lpq (list of cupy ndarray): three-center RI matrices in MO space.

    Kwarg:
        mu (double): chemical potential.

    Returns:
        exci (double array): ppRPA eigenvalue.
        xy (double ndarray): ppRPA eigenvector.
        ec (double): correlation energy from one subspace.
    """
    nmo = (len(mo_energy[0]), len(mo_energy[1]))
    nvir = (nmo[0]-nocc[0], nmo[1]-nocc[1])
    if mu is None:
        mu = get_chemical_potential(nocc, mo_energy)
    oo_dim = nocc[0] * nocc[1]
    vv_dim = nvir[0] * nvir[1]

    # ==================> whole matrix in the subspace<==================
    # C    B^T
    # B     A
    # the blocks are contracted into M
    M = cp.empty((oo_dim + vv_dim, oo_dim + vv_dim))

    # ===========================> A matrix <============================
    # <ab|cd>
    contract(
        'Pac,Pbd->abcd', Lpq[0][:, nocc[0]:, nocc[0]:], Lpq[1][:, nocc[1]:, nocc[1]:],
        out=M[oo_dim:, oo_dim:].reshape(nvir[0], nvir[1], nvir[0], nvir[1]))
    # delta_ac delta_bd (e_a + e_b - 2 * mu)
    orb_sum = numpy.asarray(
        mo_energy[0][nocc[0]:, None] + mo_energy[1][None, nocc[1]:]
    ).reshape(-1)
    orb_sum -= 2.0 * mu
    M[cp.arange(oo_dim, oo_dim + vv_dim), cp.arange(oo_dim, oo_dim + vv_dim)] += cp.asarray(orb_sum)
    trace_A = float(cp.trace(M[oo_dim:, oo_dim:]))

    # ===========================> B matrix <============================
    # <ab|ij>
    contract(
        'Pai,Pbj->abij', Lpq[0][:, nocc[0]:, :nocc[0]], Lpq[1][:, nocc[1]:, :nocc[1]],
        out=M[oo_dim:, :oo_dim].reshape(nvir[0], nvir[1], nocc[0], nocc[1]))
    M[:oo_dim, oo_dim:] = M[oo_dim:, :oo_dim].T

    # ===========================> C matrix <============================
    # <ij|kl>
    contract(
        'Pik,Pjl->ijkl', Lpq[0][:, :nocc[0], :nocc[0]], Lpq[1][:, :nocc[1], :nocc[1]],
        out=M[:oo_dim, :oo_dim].reshape(nocc[0], nocc[1], nocc[0], nocc[1]))
    # - delta_ik delta_jl (e_i + e_j - 2 * mu)
    orb_sum = numpy.asarray(
        mo_energy[0][:nocc[0], None] + mo_energy[1][None, :nocc[1]]
    ).reshape(-1)
    orb_sum -= 2.0 * mu
    M[cp.arange(oo_dim), cp.arange(oo_dim)] -= cp.asarray(orb_sum)

    # =====================> solve for eigenpairs <======================
    exci, xy = eig_pprpa(M, oo_dim)

    sum_exci = numpy.sum(exci[oo_dim:])
    ec = sum_exci - trace_A

    return exci, xy, ec


class UppRPA_direct(upprpa_direct_cpu.UppRPA_direct):
    """Direct solver class for unrestricted ppRPA on one GPU.

    Takes a UHF/UKS or ROHF/ROKS mean-field object (PySCF or gpu4pyscf) instead of nocc,
    mo_energy and Lpq, and computes the density-fitting integrals of the active space on the GPU.
    Results are numpy arrays as in lib_pprpa.upprpa_direct.UppRPA_direct.

    Args:
        mf: mean-field object.

    Kwargs:
        nocc_act (int or tuple of int): number of active occupied orbitals, (nalpha, nbeta)
        nvir_act (int or tuple of int): number of active virtual orbitals, (nalpha, nbeta)
        auxbasis (str): auxiliary basis set for density fitting
        hh_state (int): number of hole-hole states to print
        pp_state (int): number of particle-particle states to print
        nelec (str): 'n-2' for ppRPA and 'n+2' for hhRPA
        print_thresh (float): threshold for printing component
    """

    def __init__(
            self, mf, nocc_act=None, nvir_act=None, auxbasis=None, hh_state=5, pp_state=5,
            nelec='n-2', print_thresh=0.1):
        self.mol = mf.mol  # mol (or cell) object
        self._scf = mf  # mean-field object
        self.auxbasis = auxbasis  # auxiliary basis set for density fitting
        self.with_df = None  # density-fitting object

        # active space, as lib_pprpa.pyscf_util.get_pyscf_input_mol_u
        mo_energy = cp.asnumpy(mf.mo_energy)
        if mo_energy.ndim == 1:
            # ROHF/ROKS orbitals for both spins, as lib_pprpa.pyscf_util.get_pyscf_input_mol
            mo_energy = numpy.array([mo_energy, mo_energy])
        nmo = (len(mo_energy[0]), len(mo_energy[1]))
        nocc = mf.nelec
        nvir = (nmo[0] - nocc[0], nmo[1] - nocc[1])
        if nocc_act is None:
            nocc_act = nocc
        else:
            if isinstance(nocc_act, (int, numpy.int64)):
                nocc_act = [nocc_act, nocc_act]
            nocc_act = (min(nocc[0], nocc_act[0]), min(nocc[1], nocc_act[1]))
        if nvir_act is None:
            nvir_act = nvir
        else:
            if isinstance(nvir_act, (int, numpy.int64)):
                nvir_act = [nvir_act, nvir_act]
            nvir_act = (min(nvir[0], nvir_act[0]), min(nvir[1], nvir_act[1]))

        self.nocc = nocc_act
        self.mo_energy = [
            mo_energy[0, (nocc[0]-nocc_act[0]):(nocc[0]+nvir_act[0])],
            mo_energy[1, (nocc[1]-nocc_act[1]):(nocc[1]+nvir_act[1])]]
        self.Lpq = None  # computed in kernel
        self.nocc_fro = (nocc[0] - nocc_act[0], nocc[1] - nocc_act[1])  # number of frozen occupied orbitals
        self.hh_state = hh_state
        self.pp_state = pp_state
        self.print_thresh = print_thresh

        # ======================> internal flags <=======================
        # number of orbitals
        self.nmo = (len(self.mo_energy[0]), len(self.mo_energy[1]))
        # number of virtual orbitals
        self.nvir = (self.nmo[0] - self.nocc[0], self.nmo[1] - self.nocc[1])
        # number of auxiliary basis functions
        self.naux = None
        # chemical potential
        self.mu = None
        # 'n-2' for ppRPA, 'n+2' for hhRPA
        self.nelec = nelec

        # =========================> results <===========================
        self.ec = None  # correlation energy [aaaa, bbbb, abab]
        self.exci = None  # two-electron addition energy [aaaa, bbbb, abab]
        self.xy = None  # ppRPA eigenvector [aaaa, bbbb, abab]

        print_citation()

        return

    def check_memory(self):
        # ====================> calculate dimensions <===================
        # (alpha, alpha) subspace
        aafull_dim = int(self.nvir[0] * (self.nvir[0] - 1) / 2) + int(self.nocc[0] * (self.nocc[0] - 1) / 2)
        # (alpha, beta) subspace
        abfull_dim = int(self.nvir[0] * self.nvir[1]) + int(self.nocc[0] * self.nocc[1])
        # (beta, beta) subspace
        bbfull_dim = int(self.nvir[1] * (self.nvir[1] - 1) / 2) + int(self.nocc[1] * (self.nocc[1] - 1) / 2)

        full_dim = max(aafull_dim, abfull_dim, bbfull_dim)

        # ppRPA matrix, L^T W L and the eigh workspace on the GPU
        mem = (5 * full_dim * full_dim) * 8 / 1.0e6
        if mem < 1000:
            print("U-ppRPA needs at least %d MB GPU memory." % mem)
        else:
            print("U-ppRPA needs at least %.1f GB GPU memory." % (mem / 1.0e3))
        return

    initialize_df = pprpa_direct_gpu.ppRPA_direct.initialize_df
    ao2mo = pprpa_direct_gpu.ppRPA_direct.ao2mo

    def get_Lpq(self):
        """Compute the three-center density-fitting matrices in active MO space, if not given."""
        if self.Lpq is None:
            start_clock("U-ppRPA density fitting on GPU")
            self.initialize_df(auxbasis=self.auxbasis)
            mo_coeff = cp.asarray(self._scf.mo_coeff)
            if mo_coeff.ndim == 2:
                # ROHF/ROKS orbitals for both spins
                mo_coeff = cp.array([mo_coeff, mo_coeff])
            self.Lpq = [
                self.ao2mo(mo_coeff[0][:, self.nocc_fro[0]:self.nocc_fro[0] + self.nmo[0]]),
                self.ao2mo(mo_coeff[1][:, self.nocc_fro[1]:self.nocc_fro[1] + self.nmo[1]])]
            stop_clock("U-ppRPA density fitting on GPU")
        self.Lpq = [cp.asarray(self.Lpq[0]), cp.asarray(self.Lpq[1])]
        self.naux = self.Lpq[0].shape[0]
        return self.Lpq

    def kernel(self, subspace=['aa', 'bb', 'ab']):
        self.check_parameter()
        self.get_Lpq()
        self.dump_flags()
        self.check_memory()

        if 'aa' in subspace:
            start_clock("U-ppRPA direct: (alpha alpha, alpha alpha)")
            aa_exci, aa_xy, aa_ec = diagonalize_pprpa_subspace_same_spin(
                self.nocc[0], self.mo_energy[0], self.Lpq[0], mu=self.mu
            )
            stop_clock("U-ppRPA direct: (alpha alpha, alpha alpha)")
        else:
            aa_exci = aa_xy = aa_ec = None

        if 'bb' in subspace:
            start_clock("U-ppRPA direct: (beta beta, beta beta)")
            bb_exci, bb_xy, bb_ec = diagonalize_pprpa_subspace_same_spin(
                self.nocc[1], self.mo_energy[1], self.Lpq[1], mu=self.mu
            )
            stop_clock("U-ppRPA direct: (beta beta, beta beta)")
        else:
            bb_exci = bb_xy = bb_ec = None

        if 'ab' in subspace:
            start_clock("U-ppRPA direct: (alpha beta, alpha beta)")
            ab_exci, ab_xy, ab_ec = diagonalize_pprpa_subspace_diff_spin(
                self.nocc, self.mo_energy, self.Lpq, mu=self.mu
            )
            stop_clock("U-ppRPA direct: (alpha beta, alpha beta)")
        else:
            ab_exci = ab_xy = ab_ec = None

        self.ec = [aa_ec, bb_ec, ab_ec]
        self.exci = [aa_exci, bb_exci, ab_exci]
        self.xy = [aa_xy, bb_xy, ab_xy]

        return


class UppRPA_direct_gamma(UppRPA_direct):
    """Direct solver class for unrestricted ppRPA on one GPU, for Gamma-point supercells.

    Same as UppRPA_direct, with the Gaussian density fitting (GDF) of gpu4pyscf.
    """
    def __init__(
            self, mf, nocc_act=None, nvir_act=None, auxbasis=None, hh_state=5, pp_state=5,
            nelec='n-2', print_thresh=0.1):
        if abs(mf.kpt).max() > 1e-9:
            raise NotImplementedError
        warn_pbc2d_eri(mf)

        UppRPA_direct.__init__(
            self, mf, nocc_act=nocc_act, nvir_act=nvir_act, auxbasis=auxbasis, hh_state=hh_state,
            pp_state=pp_state, nelec=nelec, print_thresh=print_thresh)

        return

    initialize_df = pprpa_direct_gpu.ppRPA_direct_gamma.initialize_df
    ao2mo = pprpa_direct_gpu.ppRPA_direct_gamma.ao2mo
