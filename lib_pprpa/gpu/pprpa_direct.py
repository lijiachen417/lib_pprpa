"""Spin-restricted ppRPA by direct diagonalization, on one GPU.

GPU version of lib_pprpa.pprpa_direct. The ppRPA matrix is built on the GPU in the same way.
There is no non-symmetric eigensolver on the GPU, so W M is diagonalized through the Cholesky
factorization M = L L^T, which needs M to be positive definite (chemical potential inside the gap
and a ppRPA-stable reference). Some cuSOLVER versions limit the eigenvalue problem to N <= 32736.

Density-fitting integrals are computed on the GPU with gpu4pyscf, following fcdmft.gpu.gw:
DF for molecules (ppRPA_direct) and GDF for Gamma-point supercells (ppRPA_direct_gamma).
"""
import cupy as cp
import cupyx
import cupyx.scipy.linalg
import numpy

from pyscf.pbc.df.df_ao2mo import warn_pbc2d_eri
from pyscf.tdscf.rhf import _charge_center

from gpu4pyscf.df import DF, make_auxbasis
from gpu4pyscf.lib.cupy_helper import get_avail_mem
from gpu4pyscf.lib.cutensor import contract
from gpu4pyscf.pbc.df import GDF

from lib_pprpa import pprpa_direct as pprpa_direct_cpu
from lib_pprpa.pprpa_util import get_chemical_potential, start_clock, stop_clock, print_citation


def diagonalize_pprpa_singlet(nocc, mo_energy, Lpq, mu=None):
    """Diagonalize singlet ppRPA matrix on the GPU.

    Reference:
    [1] https://doi.org/10.1063/1.4828728

    Args:
        nocc (int): number of occupied orbitals.
        mo_energy (double array): orbital energy.
        Lpq (cupy ndarray): three-center density-fitting matrix in MO space.
        mu (double, optional): chemical potential. Defaults to None.

    Returns:
        exci (double array): ppRPA eigenvalue.
        xy (double ndarray): ppRPA eigenvector.
        ec (double): singlet correlation energy.
    """
    nmo = len(mo_energy)
    nvir = nmo - nocc
    if mu is None:
        mu = get_chemical_potential(nocc=nocc, mo_energy=mo_energy)
    mo_energy = cp.asarray(mo_energy)

    oo_dim = int((nocc + 1) * nocc / 2)  # number of hole-hole pairs
    vv_dim = int((nvir + 1) * nvir / 2)  # number of particle-particle pairs

    # low triangular index (including diagonal)
    tri_row_o, tri_col_o = cp.tril_indices(nocc)
    tri_row_v, tri_col_v = cp.tril_indices(nvir)

    # ppRPA matrix
    # | C B^T |
    # | B A   |
    M = cp.empty((oo_dim + vv_dim, oo_dim + vv_dim))

    # A matrix: particle-particle block
    # the four-index A does not fit on the GPU, so it is built for a batch of a at a time,
    # which takes about 4 * nbatch * nvir^3 doubles
    nbatch = max(1, int(get_avail_mem() * 0.8) // (32 * max(nvir, 1)**3))
    for a0 in range(0, nvir, nbatch):
        a1 = min(a0 + nbatch, nvir)
        # two-electron integral part, <ab|cd>+<ab|dc>
        A = contract("Pac,Pbd->abcd", Lpq[:, nocc+a0:nocc+a1, nocc:], Lpq[:, nocc:, nocc:])
        A += contract("Pad,Pbc->abcd", Lpq[:, nocc+a0:nocc+a1, nocc:], Lpq[:, nocc:, nocc:])
        # scale the diagonal elements
        A[cp.arange(a1 - a0), cp.arange(a0, a1)] *= 1.0 / numpy.sqrt(2)  # a=b
        A = A.transpose(2, 3, 0, 1)  # A_{ab,cd} to A_{cd,ab}
        A[cp.diag_indices(nvir)] *= 1.0 / numpy.sqrt(2)  # c=d
        A = A.transpose(2, 3, 0, 1)  # A_{cd,ab} to A_{ab,cd}
        # take only low-triangular part, rows of the pairs a0 <= a < a1
        k0, k1 = a0 * (a0 + 1) // 2, a1 * (a1 + 1) // 2
        A = A[tri_row_v[k0:k1] - a0, tri_col_v[k0:k1], ...]
        M[oo_dim+k0:oo_dim+k1, oo_dim:] = A[..., tri_row_v, tri_col_v]
        del A
    # orbital energy part
    orb_sum = mo_energy[nocc + tri_row_v] + mo_energy[nocc + tri_col_v] - 2.0 * mu
    M[cp.arange(oo_dim, oo_dim + vv_dim), cp.arange(oo_dim, oo_dim + vv_dim)] += orb_sum
    trace_A = float(cp.trace(M[oo_dim:, oo_dim:]))

    # B matrix: particle-hole block
    # two-electron integral part, <ab|ij>+<ab|ji>
    B = contract("Pai,Pbj->abij", Lpq[:, nocc:, :nocc], Lpq[:, nocc:, :nocc])
    B += contract("Paj,Pbi->abij", Lpq[:, nocc:, :nocc], Lpq[:, nocc:, :nocc])
    # scale the diagonal elements
    B[cp.diag_indices(nvir)] *= 1.0 / numpy.sqrt(2)  # a=b
    B = B.transpose(2, 3, 0, 1)  # B_{ab,ij} to B_{ij,ab}
    B[cp.diag_indices(nocc)] *= 1.0 / numpy.sqrt(2)  # i=j
    B = B.transpose(2, 3, 0, 1)  # B_{ij,ab} to B_{ab,ij}
    # take only low-triangular part
    B = B[tri_row_v, tri_col_v, ...]
    M[oo_dim:, :oo_dim] = B[..., tri_row_o, tri_col_o]
    M[:oo_dim, oo_dim:] = M[oo_dim:, :oo_dim].T
    del B

    # C matrix: hole-hole block
    # two-electron integral part, <ij|kl>+<ij|lk>
    C = contract("Pik,Pjl->ijkl", Lpq[:, :nocc, :nocc], Lpq[:, :nocc, :nocc])
    C += contract("Pil,Pjk->ijkl", Lpq[:, :nocc, :nocc], Lpq[:, :nocc, :nocc])
    # scale the diagonal elements
    C[cp.diag_indices(nocc)] *= 1.0 / numpy.sqrt(2)  # i=j
    C = C.transpose(2, 3, 0, 1)  # C_{ij,kl} to C_{kl,ij}
    C[cp.diag_indices(nocc)] *= 1.0 / numpy.sqrt(2)  # k=l
    C = C.transpose(2, 3, 0, 1)  # C_{kl,ij} to C_{ij,kl}
    # take only low-triangular part
    C = C[tri_row_o, tri_col_o, ...]
    M[:oo_dim, :oo_dim] = C[..., tri_row_o, tri_col_o]
    del C
    # orbital energy part
    orb_sum = mo_energy[tri_row_o] + mo_energy[tri_col_o] - 2.0 * mu
    M[cp.arange(oo_dim), cp.arange(oo_dim)] -= orb_sum

    # diagonalize ppRPA matrix
    exci, xy = eig_pprpa(M, oo_dim)

    sum_exci = numpy.sum(exci[oo_dim:])
    ec = sum_exci - trace_A

    return exci, xy, ec


def diagonalize_pprpa_triplet(nocc, mo_energy, Lpq, mu=None):
    """Diagonalize triplet ppRPA matrix on the GPU.

    Reference:
    [1] https://doi.org/10.1063/1.4828728

    Args:
        nocc (int): number of occupied orbitals.
        mo_energy (double array): orbital energy.
        Lpq (cupy ndarray): three-center density-fitting matrix in MO space.
        mu (double, optional): chemical potential. Defaults to None.

    Returns:
        exci (double array): ppRPA eigenvalue.
        xy (double ndarray): ppRPA eigenvector.
        ec (double): triplet correlation energy, with a factor of 3.
    """
    nmo = len(mo_energy)
    nvir = nmo - nocc
    if mu is None:
        mu = get_chemical_potential(nocc=nocc, mo_energy=mo_energy)
    mo_energy = cp.asarray(mo_energy)

    oo_dim = int((nocc - 1) * nocc / 2)  # number of hole-hole pairs
    vv_dim = int((nvir - 1) * nvir / 2)  # number of particle-particle pairs

    # low triangular index (not including diagonal)
    tri_row_o, tri_col_o = cp.tril_indices(nocc, -1)
    tri_row_v, tri_col_v = cp.tril_indices(nvir, -1)

    # ppRPA matrix
    # | C B^T |
    # | B A   |
    M = cp.empty((oo_dim + vv_dim, oo_dim + vv_dim))

    # A matrix: particle-particle block
    # the four-index A does not fit on the GPU, so it is built for a batch of a at a time,
    # which takes about 4 * nbatch * nvir^3 doubles
    nbatch = max(1, int(get_avail_mem() * 0.8) // (32 * max(nvir, 1)**3))
    for a0 in range(0, nvir, nbatch):
        a1 = min(a0 + nbatch, nvir)
        # two-electron integral part, <ab|cd>-<ab|dc>
        A = contract("Pac,Pbd->abcd", Lpq[:, nocc+a0:nocc+a1, nocc:], Lpq[:, nocc:, nocc:])
        A -= contract("Pad,Pbc->abcd", Lpq[:, nocc+a0:nocc+a1, nocc:], Lpq[:, nocc:, nocc:])
        # take only low-triangular part, rows of the pairs a0 <= a < a1
        k0, k1 = a0 * (a0 - 1) // 2, a1 * (a1 - 1) // 2
        A = A[tri_row_v[k0:k1] - a0, tri_col_v[k0:k1], ...]
        M[oo_dim+k0:oo_dim+k1, oo_dim:] = A[..., tri_row_v, tri_col_v]
        del A
    # orbital energy part
    orb_sum = mo_energy[nocc + tri_row_v] + mo_energy[nocc + tri_col_v] - 2.0 * mu
    M[cp.arange(oo_dim, oo_dim + vv_dim), cp.arange(oo_dim, oo_dim + vv_dim)] += orb_sum
    trace_A = float(cp.trace(M[oo_dim:, oo_dim:]))

    # B matrix: particle-hole block
    # two-electron integral part, <ab|ij>-<ab|ji>
    B = contract("Pai,Pbj->abij", Lpq[:, nocc:, :nocc], Lpq[:, nocc:, :nocc])
    B -= contract("Paj,Pbi->abij", Lpq[:, nocc:, :nocc], Lpq[:, nocc:, :nocc])
    # take only low-triangular part
    B = B[tri_row_v, tri_col_v, ...]
    M[oo_dim:, :oo_dim] = B[..., tri_row_o, tri_col_o]
    M[:oo_dim, oo_dim:] = M[oo_dim:, :oo_dim].T
    del B

    # C matrix: hole-hole block
    # two-electron integral part, <ij|kl>-<ij|lk>
    C = contract("Pik,Pjl->ijkl", Lpq[:, :nocc, :nocc], Lpq[:, :nocc, :nocc])
    C -= contract("Pil,Pjk->ijkl", Lpq[:, :nocc, :nocc], Lpq[:, :nocc, :nocc])
    # take only low-triangular part
    C = C[tri_row_o, tri_col_o, ...]
    M[:oo_dim, :oo_dim] = C[..., tri_row_o, tri_col_o]
    del C
    # orbital energy part
    orb_sum = mo_energy[tri_row_o] + mo_energy[tri_col_o] - 2.0 * mu
    M[cp.arange(oo_dim), cp.arange(oo_dim)] -= orb_sum

    # diagonalize ppRPA matrix
    exci, xy = eig_pprpa(M, oo_dim)

    sum_exci = numpy.sum(exci[oo_dim:])
    ec = (sum_exci - trace_A) * 3.0

    return exci, xy, ec


def eig_pprpa(M, oo_dim):
    """Diagonalize W M on the GPU, where W = [[-I,0],[0,I]] is the metric matrix.

    It replaces scipy.linalg.eig and pprpa_orthonormalize_eigenvector of the CPU code.
    With M = L L^T, L^T W L is symmetric and has the same eigenvalues as W M, and its eigenvectors u
    give the ppRPA eigenvectors z = L^-T u sqrt(|exci|), normalized as Y^2 - X^2 = +-1.
    M must be positive definite, otherwise the Cholesky factorization raises LinAlgError.

    Args:
        M (cupy ndarray): ppRPA matrix, overwritten.
        oo_dim (int): number of hole-hole pairs.

    Returns:
        exci (double array): ppRPA eigenvalue in ascending order, hole-hole states first.
        xy (double ndarray): ppRPA eigenvector.
    """
    with cupyx.errstate(linalg="raise"):
        L = cp.linalg.cholesky(M)
    # M <- L^T W L, the hole-hole rows of L only have hole-hole columns
    cp.dot(L[oo_dim:].T, L[oo_dim:], out=M)
    M[:oo_dim, :oo_dim] -= L[:oo_dim, :oo_dim].T @ L[:oo_dim, :oo_dim]
    # L waits on the host, eigh needs another 4 N^2 GPU memory
    L = L.get()
    exci, xy = cp.linalg.eigh(M)
    L = cp.asarray(L)
    # z = L^-T u, eigenvectors are columns
    xy = cupyx.scipy.linalg.solve_triangular(L.T, xy, lower=False, overwrite_b=True)
    xy *= cp.sqrt(cp.abs(exci))

    return exci.get(), xy.T.get()


def calculate_dipole_moment_MO(mf, nocc_act=None, nvir_act=None):
    """Calculate the dipole moment in MO space, as lib_pprpa.pyscf_util.calculate_dipole_moment_MO,
    for a PySCF or gpu4pyscf mean-field object.

    Args:
        mf (PySCF or gpu4pyscf mean-field object): mean-field object.
        nocc_act (int): active space size for occupied orbitals. Leave None for full space calculation
        nvir_act (int): active space size for virtual orbitals. Leave None for full space calculation

    Returns:
        mo_dip (numpy.ndarray): shape (3, nmo, nmo)
    """
    nmo = len(mf.mo_energy)
    nocc = mf.mol.nelectron // 2
    nvir = nmo - nocc
    nocc_act = nocc if nocc_act is None else min(nocc, nocc_act)
    nvir_act = nvir if nvir_act is None else min(nvir, nvir_act)
    mo_coeff = cp.asnumpy(mf.mo_coeff)[:, nocc - nocc_act : nocc + nvir_act]
    # Same formulation as in the TDDFT module
    with mf.mol.with_common_orig(_charge_center(mf.mol)):
        ao_dip = mf.mol.intor_symmetric("int1e_r", comp=3)
    return mo_coeff.T @ ao_dip @ mo_coeff


class ppRPA_direct(pprpa_direct_cpu.ppRPA_direct):
    """Spin-restricted ppRPA by direct diagonalization on one GPU.

    Takes a closed-shell mean-field object (PySCF or gpu4pyscf) instead of nocc, mo_energy and Lpq,
    and computes the density-fitting integrals of the active space on the GPU.
    Results are numpy arrays as in lib_pprpa.pprpa_direct.ppRPA_direct.
    """
    def __init__(
            self, mf, nocc_act=None, nvir_act=None, auxbasis=None, hh_state=5, pp_state=5,
            nelec="n-2", print_thresh=0.1, with_dip=False):
        self.mol = mf.mol  # mol (or cell) object
        self._scf = mf  # mean-field object
        self.auxbasis = auxbasis  # auxiliary basis set for density fitting
        self.with_df = None  # density-fitting object

        # active space, as lib_pprpa.pyscf_util.get_pyscf_input_mol_r
        nmo = len(mf.mo_energy)
        nocc = self.mol.nelectron // 2
        nvir = nmo - nocc
        nocc_act = nocc if nocc_act is None else min(nocc, nocc_act)
        nvir_act = nvir if nvir_act is None else min(nvir, nvir_act)

        # necessary input
        self.nocc = nocc_act  # number of occupied orbitals
        self.mo_energy = cp.asnumpy(mf.mo_energy)[nocc - nocc_act:nocc + nvir_act]  # orbital energy
        self.Lpq = None  # three-center RI matrix in MO space, computed in kernel
        self.nocc_fro = nocc - nocc_act  # number of frozen occupied orbitals

        # options
        self.hh_state = hh_state  # number of hole-hole states to print
        self.pp_state = pp_state  # number of particle-particle states to print
        self.nelec = nelec  # "n-2" or "n+2" for system is an N-2 or N+2 system
        self.print_thresh = print_thresh  # threshold to print component
        # vector dipole integrals in MO space
        self.mo_dip = calculate_dipole_moment_MO(mf, nocc_act, nvir_act) if with_dip else None

        # internal flags
        self.multi = None  # multiplicity
        self.nmo = len(self.mo_energy)  # number of orbitals
        self.nvir = self.nmo - self.nocc  # number of virtual orbitals
        self.naux = None  # number of auxiliary basis functions
        self.mu = None  # chemical potential

        # results
        self.ec = None  # correlation energy
        self.ec_s = None  # singlet correlation energy
        self.ec_t = None  # triplet correlation energy
        self.exci = None  # ppRPA excitation energy
        self.xy = None  # ppRPA eigenvector
        self.exci_s = None  # singlet excitation energy
        self.xy_s = None  # singlet eigenvector
        self.exci_t = None  # triplet excitation energy
        self.xy_t = None  # triplet eigenvector
        self.tdm = None  # transition dipole moments
        self.vee = None  # vertical excitation energies

        print_citation()

        return

    def check_memory(self):
        if self.multi == "s":
            oo_dim = int((self.nocc + 1) * self.nocc / 2)
            vv_dim = int((self.nvir + 1) * self.nvir / 2)
        elif self.multi == "t":
            oo_dim = int((self.nocc - 1) * self.nocc / 2)
            vv_dim = int((self.nvir - 1) * self.nvir / 2)
        full_dim = oo_dim + vv_dim

        # ppRPA matrix, L^T W L and the eigh workspace on the GPU
        mem = (5 * full_dim * full_dim) * 8 / 1.0e6
        if mem < 1000:
            print("ppRPA needs at least %d MB GPU memory." % mem)
        else:
            print("ppRPA needs at least %.1f GB GPU memory." % (mem / 1.0e3))
        return

    def initialize_df(self, auxbasis=None):
        """Initialize density fitting.

        Args:
            auxbasis (str, optional): name of auxiliary basis set. Defaults to None.
        """
        if isinstance(getattr(self._scf, "with_df", None), DF):
            self.with_df = self._scf.with_df
        else:
            self.with_df = DF(self.mol)
            if auxbasis is not None:
                self.with_df.auxbasis = auxbasis
            else:
                try:
                    self.with_df.auxbasis = make_auxbasis(self.mol, mp2fit=True)
                except RuntimeError:
                    self.with_df.auxbasis = make_auxbasis(self.mol, mp2fit=False)
        if self.with_df._cderi is None:
            self.with_df.build()
        return

    def ao2mo(self, mo_coeff):
        """Transform density-fitting integral from AO to MO.

        Args:
            mo_coeff (double ndarray): coefficient from AO to MO.

        Returns:
            Lpq (cupy ndarray): three-center density-fitting matrix in MO.
        """
        mo = cp.asarray(mo_coeff)
        nao, nmo = mo.shape
        naux = self.with_df.naux
        Lpq = cp.empty((naux, nmo, nmo))
        buf = None
        p0 = 0
        for Lao, _ in self.with_df.loop():
            p1 = p0 + Lao.shape[0]
            if buf is None:
                # first block is the largest; later blocks reuse it
                buf = cp.empty(Lao.shape[0] * nao * nmo)
            tmp = buf[:(p1 - p0) * nao * nmo].reshape(p1 - p0, nao, nmo)
            contract("Pmn,ni->Pmi", Lao, mo, out=tmp)
            contract("Pmi,mj->Pij", tmp, mo, out=Lpq[p0:p1])
            p0 = p1
        assert p0 == naux, "cderi loop produced fewer rows than expected"
        return Lpq

    def get_Lpq(self):
        """Compute the three-center density-fitting matrix in active MO space, if not given."""
        if self.Lpq is None:
            start_clock("ppRPA density fitting on GPU")
            self.initialize_df(auxbasis=self.auxbasis)
            mo_coeff = cp.asarray(self._scf.mo_coeff)[:, self.nocc_fro:self.nocc_fro + self.nmo]
            self.Lpq = self.ao2mo(mo_coeff)
            stop_clock("ppRPA density fitting on GPU")
        self.Lpq = cp.asarray(self.Lpq)
        self.naux = self.Lpq.shape[0]
        return self.Lpq

    def kernel(self, multi):
        self.multi = multi
        self.check_parameter()
        self.get_Lpq()
        self.dump_flags()
        self.check_memory()
        start_clock("ppRPA direct: %s" % multi)
        if self.multi == "s":
            self.exci_s, self.xy_s, self.ec_s = diagonalize_pprpa_singlet(
                nocc=self.nocc, mo_energy=self.mo_energy, Lpq=self.Lpq,
                mu=self.mu)
        elif multi == "t":
            self.exci_t, self.xy_t, self.ec_t = diagonalize_pprpa_triplet(
                nocc=self.nocc, mo_energy=self.mo_energy, Lpq=self.Lpq,
                mu=self.mu)
        stop_clock("ppRPA direct: %s" % multi)
        return

    def get_correlation(self):
        self.check_parameter(ignore_multi=True)
        self.get_Lpq()
        start_clock("ppRPA correlation energy")
        if self.ec_s is None:
            self.exci_s, self.xy_s, self.ec_s = diagonalize_pprpa_singlet(
                nocc=self.nocc, mo_energy=self.mo_energy, Lpq=self.Lpq,
                mu=self.mu)

        if self.ec_t is None:
            self.exci_t, self.xy_t, self.ec_t = diagonalize_pprpa_triplet(
                nocc=self.nocc, mo_energy=self.mo_energy, Lpq=self.Lpq,
                mu=self.mu)
        stop_clock("ppRPA correlation energy")
        self.ec = self.ec_s + self.ec_t
        return self.ec


class ppRPA_direct_gamma(ppRPA_direct):
    """Spin-restricted ppRPA by direct diagonalization on one GPU, for Gamma-point supercells.

    Same as ppRPA_direct, with the Gaussian density fitting (GDF) of gpu4pyscf.
    """
    def __init__(
            self, mf, nocc_act=None, nvir_act=None, auxbasis=None, hh_state=5, pp_state=5,
            nelec="n-2", print_thresh=0.1, with_dip=False):
        if abs(mf.kpt).max() > 1e-9:
            raise NotImplementedError
        warn_pbc2d_eri(mf)

        ppRPA_direct.__init__(
            self, mf, nocc_act=nocc_act, nvir_act=nvir_act, auxbasis=auxbasis, hh_state=hh_state,
            pp_state=pp_state, nelec=nelec, print_thresh=print_thresh, with_dip=with_dip)

        return

    def initialize_df(self, auxbasis=None):
        """Initialize Gaussian density fitting.

        Args:
            auxbasis (str, optional): name of auxiliary basis set. Defaults to None.
        """
        # use GDF, not the default FFTDF
        if isinstance(getattr(self._scf, "with_df", None), GDF):
            self.with_df = self._scf.with_df
        else:
            self.with_df = GDF(self.mol)
            if auxbasis is not None:
                self.with_df.auxbasis = auxbasis
            else:
                try:
                    self.with_df.auxbasis = make_auxbasis(self.mol, mp2fit=True)
                except RuntimeError:
                    self.with_df.auxbasis = make_auxbasis(self.mol, mp2fit=False)
        if self.with_df._cderi is None:
            self.with_df.build()
        return

    def ao2mo(self, mo_coeff):
        """Transform Gamma-point density-fitting integral from AO to MO.

        Args:
            mo_coeff (double ndarray): coefficient from AO to MO.

        Returns:
            Lpq (cupy ndarray): three-center density-fitting matrix in MO.
        """
        mo = cp.asarray(mo_coeff)
        nao, nmo = mo.shape
        naux = self.with_df.get_naoaux()
        if self.mol.dimension == 2 and self.with_df._cderip:
            # the negative-metric part of 2D cells is kept, and its sign ignored,
            # as lib_pprpa.pyscf_util.get_pyscf_input_sc
            naux += self.with_df._cderip[0].shape[0]
        Lpq = cp.empty((naux, nmo, nmo))
        buf = None
        p0 = 0
        for LpqR, _, _ in self.with_df.loop_gamma_point(self.with_df.get_blksize()):
            p1 = p0 + LpqR.shape[0]
            if buf is None:
                # first block is the largest; later blocks reuse it
                buf = cp.empty(LpqR.shape[0] * nao * nmo)
            tmp = buf[:(p1 - p0) * nao * nmo].reshape(p1 - p0, nao, nmo)
            contract("Pmn,ni->Pmi", LpqR, mo, out=tmp)
            contract("Pmi,mj->Pij", tmp, mo, out=Lpq[p0:p1])
            p0 = p1
        assert p0 == naux, "cderi loop produced fewer rows than expected"
        return Lpq
