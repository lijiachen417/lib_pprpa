"""Spin-restricted ppRPA with the Davidson algorithm, on one GPU.

GPU version of lib_pprpa.pprpa_davidson with density-fitting integrals. The integrals, the trial
vectors and their products with the ppRPA matrix are on the GPU; the subspace eigenvalue problem
is solved on the host.

Density-fitting integrals are computed on the GPU with gpu4pyscf, as in lib_pprpa.gpu.pprpa_direct:
DF for molecules (ppRPA_Davidson) and GDF for Gamma-point supercells (ppRPA_Davidson_gamma).
"""
import cupy as cp
import numpy as np
import scipy.linalg
from pathlib import Path

from pyscf.pbc.df.df_ao2mo import warn_pbc2d_eri

from gpu4pyscf.lib.cupy_helper import get_avail_mem
from gpu4pyscf.lib.cutensor import contract

from lib_pprpa import pprpa_davidson as pprpa_davidson_cpu
from lib_pprpa.gpu import pprpa_direct as pprpa_direct_gpu
from lib_pprpa.gpu.pprpa_direct import diagonalize_pprpa_singlet, diagonalize_pprpa_triplet, \
    calculate_dipole_moment_MO
from lib_pprpa.pprpa_direct import pprpa_orthonormalize_eigenvector
from lib_pprpa.pprpa_util import inner_product, start_clock, stop_clock, int2ordinal


def kernel(pprpa):
    # initialize trial vector and product matrix
    normal_setup = True
    if pprpa.checkpoint_file is not None and Path(pprpa.checkpoint_file).exists():
        checkpoint_data = pprpa._load_pprpa_checkpoint()
        if checkpoint_data is not None:
            tri_size = pprpa.max_vec + pprpa.nroot
            tri_vec = cp.zeros((tri_size, pprpa.full_dim), dtype=np.double)
            tri_vec_sig = np.zeros(tri_size, dtype=np.double)
            ntri = checkpoint_data.ntri
            tri_vec[:ntri] = cp.asarray(checkpoint_data.tri_vec)
            tri_vec_sig[:ntri] = checkpoint_data.tri_vec_sig
            mv_prod = cp.zeros_like(tri_vec)
            mv_prod[:ntri] = pprpa.contraction(tri_vec[:ntri])
            nprod = ntri
            normal_setup = False

    if normal_setup:
        # the maximum size is max_vec + nroot for compacting
        tri_size = pprpa.max_vec + pprpa.nroot
        tri_vec = cp.zeros((tri_size, pprpa.full_dim), dtype=np.double)
        tri_vec_sig = np.zeros(tri_size, dtype=np.double)
        if pprpa.channel == "pp":
            ntri = min(pprpa.nroot * 4, pprpa.vv_dim)
        else:
            ntri = min(pprpa.nroot * 4, pprpa.oo_dim)
        if pprpa.trial == "identity":
            tri_vec[:ntri], tri_vec_sig[:ntri] = get_identity_trial_vector(
                pprpa=pprpa, ntri=ntri)
        elif pprpa.trial == "subspace":
            tri_vec[:ntri], tri_vec_sig[:ntri] = get_subspace_trial_vector(
                pprpa=pprpa, ntri=ntri, channel=pprpa.channel,
                nocc_sub=pprpa.nocc_sub, nvir_sub=pprpa.nvir_sub)
        else:
            raise ValueError("trial vector method not recognized.")
        nprod = 0  # number of contracted vectors
        mv_prod = cp.zeros_like(tri_vec)  # ppRPA matrix vector product

    iter = 0
    while iter < pprpa.max_iter:
        print(
            "\nppRPA Davidson %s iteration, ntri= %d , nprod= %d ." %
            (int2ordinal(iter + 1), ntri, nprod), flush=True)
        mv_prod[nprod:ntri] = pprpa.contraction(tri_vec=tri_vec[nprod:ntri])
        nprod = ntri

        first_state, v_tri = _pprpa_subspace_diag(
            pprpa=pprpa, ntri=ntri, tri_vec=tri_vec,
            tri_vec_sig=tri_vec_sig, mv_prod=mv_prod)

        # If the subspace is too large, compact the subspace
        if ntri > pprpa.max_vec and pprpa._compact_subspace is True:
            ntri = _pprpa_compact_space(
            pprpa=pprpa, first_state=first_state, tri_vec=tri_vec,
            tri_vec_sig=tri_vec_sig, mv_prod=mv_prod, v_tri=v_tri)
            nprod = 0
            first_state, v_tri = _pprpa_subspace_diag(
                pprpa=pprpa, ntri=ntri, tri_vec=tri_vec,
                tri_vec_sig=tri_vec_sig, mv_prod=mv_prod)

        ntri_old = ntri
        conv, ntri = _pprpa_expand_space(
            pprpa=pprpa, first_state=first_state, tri_vec=tri_vec,
            tri_vec_sig=tri_vec_sig, mv_prod=mv_prod, v_tri=v_tri)
        print("add %d new trial vectors." % (ntri - ntri_old))
        if pprpa.checkpoint_file and pprpa.update_checkpoint:
            pprpa._save_pprpa_checkpoint(conv, ntri, tri_vec[:ntri].get(), tri_vec_sig)

        iter += 1
        if conv:
            break

    assert conv, "ppRPA Davidson algorithm is not converged!"
    print("\nppRPA Davidson converged in %d iterations, final subspace size = %d" % (
        iter, nprod))

    pprpa.xy = pprpa.xy.get()
    pprpa_orthonormalize_eigenvector(
        multi=pprpa.multi, nocc=pprpa.nocc, exci=pprpa.exci, xy=pprpa.xy)

    return


# Davidson algorithm functions
def get_identity_trial_vector(pprpa, ntri):
    """Generate initial trial vectors in particle-particle or hole-hole channel.
    The order is determined by the pair orbital energy summation.
    The initial trial vectors are diagonal, and signatures are all 1 or -1.

    The pairs are those found by the loops of lib_pprpa.pprpa_davidson.get_identity_trial_vector,
    sorted with numpy.lexsort; pairs with the same summation are in the order of the loops.

    Args:
        pprpa (ppRPA_Davidson): ppRPA_Davidson object.
        ntri (int): the number of initial trial vectors.

    Returns:
        tri_vec (cupy ndarray): initial trial vectors.
        tri_vec_sig (double ndarray): signature of initial trial vectors.
    """

    is_singlet = 1 if pprpa.multi == "s" else 0

    mo_energy = pprpa.mo_energy
    tri_vec = cp.zeros(shape=[ntri, pprpa.full_dim], dtype=np.double)
    if pprpa.channel == "pp":
        # find particle-particle pairs with lowest orbital energy summation,
        # then in ascending order of p and q
        tri_row_v, tri_col_v = np.tril_indices(pprpa.nvir, is_singlet-1)
        eig_sum = mo_energy[pprpa.nocc + tri_row_v] + mo_energy[pprpa.nocc + tri_col_v]
        pq = np.lexsort((tri_col_v, tri_row_v, eig_sum))[:ntri]
        tri_vec[cp.arange(ntri), cp.asarray(pprpa.oo_dim + pq)] = 1.0
        tri_vec_sig = np.ones(shape=[ntri], dtype=np.double)
    else:
        # find hole-hole pairs with highest orbital energy summation,
        # then in descending order of q and p
        tri_row_o, tri_col_o = np.tril_indices(pprpa.nocc, is_singlet-1)
        eig_sum = mo_energy[tri_row_o] + mo_energy[tri_col_o]
        pq = np.lexsort((-tri_row_o, -tri_col_o, -eig_sum))[:ntri]
        tri_vec[cp.arange(ntri), cp.asarray(pq)] = 1.0
        tri_vec_sig = -np.ones(shape=[ntri], dtype=np.double)

    return tri_vec, tri_vec_sig


def get_subspace_trial_vector(pprpa, ntri, channel=None, nocc_sub=40, nvir_sub=40):
    """Get trial vector from subspace diagonalization.

    Parameters
    ----------
    pprpa : ppRPA_Davidson
        ppRPA_Davidson object.
    ntri : int
        number of trial vectors.
    channel : str, optional
        channel to get ppRPA roots. "pp" or "hh", by default pprpa.channel
    nocc_sub : int, optional
        number of occupied orbitals in the subspace, by default 40
    nvir_sub : int, optional
        number of virtual orbitals in the subspace, by default 40

    Returns
    -------
    tri_vec: cupy ndarray
        initial trial vector.
    tri_vec_sig: double array
        signature of initial trial vector.
    """
    if channel is None:
        channel = pprpa.channel

    nocc_sub = min(pprpa.nocc, nocc_sub)
    nvir_sub = min(pprpa.nvir, nvir_sub)
    if pprpa.multi == "s":
        oo_dim_sub = int((nocc_sub + 1) * nocc_sub / 2)
        vv_dim_sub = int((nvir_sub + 1) * nvir_sub / 2)
        is_singlet = 1
    elif pprpa.multi == "t":
        oo_dim_sub = int((nocc_sub - 1) * nocc_sub / 2)
        vv_dim_sub = int((nvir_sub - 1) * nvir_sub / 2)
        is_singlet = 0

    if ntri > oo_dim_sub + vv_dim_sub:
        print("Number of trial vectors exceeds subspace size.")
        print("Use identity trial vectors instead.")
        return get_identity_trial_vector(pprpa, ntri)

    mo_energy_sub = pprpa.mo_energy[pprpa.nocc - nocc_sub : pprpa.nocc + nvir_sub]
    # only the transposed blocks oLo, oLv, vLo and vLv are kept on the GPU
    if nocc_sub > 0 and nvir_sub > 0:
        Lpo = cp.concatenate([pprpa.oLo[pprpa.nocc - nocc_sub :], pprpa.vLo[:nvir_sub]], axis=0)
        Lpv = cp.concatenate([pprpa.oLv[pprpa.nocc - nocc_sub :], pprpa.vLv[:nvir_sub]], axis=0)
        Lpq_sub = cp.concatenate([Lpo[:, :, pprpa.nocc - nocc_sub :], Lpv[:, :, :nvir_sub]], axis=2)
        del Lpo, Lpv
    elif nocc_sub == 0:
        Lpq_sub = pprpa.vLv[:nvir_sub, :, :nvir_sub]
    elif nvir_sub == 0:
        Lpq_sub = pprpa.oLo[pprpa.nocc - nocc_sub :, :, pprpa.nocc - nocc_sub :]
    Lpq_sub = Lpq_sub.transpose(1, 0, 2)

    if pprpa.multi == "s":
        xy_sub = diagonalize_pprpa_singlet(nocc_sub, mo_energy_sub, Lpq_sub, mu=pprpa.mu)[1]
    else:
        xy_sub = diagonalize_pprpa_triplet(nocc_sub, mo_energy_sub, Lpq_sub, mu=pprpa.mu)[1]
    xy_sub = cp.asarray(xy_sub)

    tri_vec = cp.zeros(shape=[ntri, pprpa.full_dim], dtype=np.double)
    if channel == "pp":
        xy_sub = xy_sub[oo_dim_sub: oo_dim_sub+ntri]
        tri_vec_sig = np.ones(shape=[ntri], dtype=np.double)
    else:
        xy_sub = cp.flip(xy_sub[oo_dim_sub-ntri:oo_dim_sub], axis=0)
        tri_vec_sig = -np.ones(shape=[ntri], dtype=np.double)

    tri_row_o, tri_col_o = cp.tril_indices(pprpa.nocc, is_singlet-1)
    tri_row_o_sub, tri_col_o_sub = cp.tril_indices(nocc_sub, is_singlet-1)
    tri_row_v, tri_col_v = cp.tril_indices(pprpa.nvir, is_singlet-1)
    tri_row_v_sub, tri_col_v_sub = cp.tril_indices(nvir_sub, is_singlet-1)

    full_oo = cp.zeros(shape=[ntri, pprpa.nocc, pprpa.nocc], dtype=np.double)
    full_vv = cp.zeros(shape=[ntri, pprpa.nvir, pprpa.nvir], dtype=np.double)
    sub_oo = cp.zeros(shape=[ntri, nocc_sub, nocc_sub], dtype=np.double)
    sub_vv = cp.zeros(shape=[ntri, nvir_sub, nvir_sub], dtype=np.double)

    # Expand subspace lower triangle xy
    # Copy subspace xy to the correct positions in the full space xy
    # Compute full space xy to lower triangle
    sub_oo[:, tri_row_o_sub, tri_col_o_sub] = xy_sub[:, :oo_dim_sub]
    sub_vv[:, tri_row_v_sub, tri_col_v_sub] = xy_sub[:, oo_dim_sub:]
    full_oo[:, pprpa.nocc-nocc_sub:, pprpa.nocc-nocc_sub:] = sub_oo
    full_vv[:, :nvir_sub, :nvir_sub] = sub_vv
    tri_vec[:, :pprpa.oo_dim] = full_oo[:, tri_row_o, tri_col_o]
    tri_vec[:, pprpa.oo_dim:] = full_vv[:, tri_row_v, tri_col_v]

    return tri_vec, tri_vec_sig


def _pprpa_contraction(pprpa, tri_vec):
    """ppRPA contraction.

    The trial vectors are contracted in batches, with the transposed blocks xLy[x,P,y] = Lpq[P,x,y]
    and Lpq[P,p,q] = Lpq[P,q,p] for real orbitals (version 1 of the CPU code):
    Lpq_z[p,P,s] = sum_r xLy[p,P,r] z_{sr}, prod[p,q] = sum_{Ps} Lpq_z[p,P,s] xLy[q,P,s].

    Parameters
    ----------
    pprpa : ppRPA_Davidson
        ppRPA_Davidson object.
    tri_vec : cupy ndarray
        Trial vector.

    Returns
    -------
    mv_prod : cupy ndarray
        Product between ppRPA matrix and trial vectors.
    """
    nocc, nvir = pprpa.nocc, pprpa.nvir
    naux = pprpa.naux
    mo_energy = cp.asarray(pprpa.mo_energy)

    ntri = tri_vec.shape[0]
    mv_prod = cp.zeros(shape=[ntri, pprpa.full_dim], dtype=np.double)

    is_singlet = 1 if pprpa.multi == "s" else 0
    tri_row_o, tri_col_o = cp.tril_indices(nocc, is_singlet - 1)
    tri_row_v, tri_col_v = cp.tril_indices(nvir, is_singlet - 1)

    # Lpq_z takes naux * max(nocc, nvir)^2 doubles per trial vector, a batch at most a quarter of
    # the free GPU memory: allocating more is slow on A100 and not faster
    nbatch = max(1, int(get_avail_mem() * 0.25) // (8 * naux * max(nocc, nvir)**2))
    buf = cp.empty(min(nbatch, ntri) * naux * max(nocc, nvir)**2)
    for i0 in range(0, ntri, nbatch):
        i1 = min(i0 + nbatch, ntri)
        # restore trial vector into full matrix
        z_oo = cp.zeros(shape=[i1 - i0, nocc, nocc], dtype=np.double)
        z_oo[:, tri_row_o, tri_col_o] = tri_vec[i0:i1, : pprpa.oo_dim]
        z_oo[:, cp.arange(nocc), cp.arange(nocc)] *= 1.0 / np.sqrt(2)
        z_vv = cp.zeros(shape=[i1 - i0, nvir, nvir], dtype=np.double)
        z_vv[:, tri_row_v, tri_col_v] = tri_vec[i0:i1, pprpa.oo_dim :]
        z_vv[:, cp.arange(nvir), cp.arange(nvir)] *= 1.0 / np.sqrt(2)

        prod_oo = cp.zeros(shape=[i1 - i0, nocc, nocc], dtype=np.double)
        prod_vv = cp.zeros(shape=[i1 - i0, nvir, nvir], dtype=np.double)
        for prod, xLy, z in ((prod_oo, pprpa.oLo, z_oo), (prod_oo, pprpa.oLv, z_vv),
                             (prod_vv, pprpa.vLo, z_oo), (prod_vv, pprpa.vLv, z_vv)):
            nx, ny = xLy.shape[0], xLy.shape[2]
            Lpq_z = buf[:(i1 - i0) * nx * naux * ny].reshape(i1 - i0, nx, naux, ny)
            contract("pPr,isr->ipPs", xLy, z, out=Lpq_z)
            prod += (Lpq_z.reshape((i1 - i0) * nx, naux * ny) @ xLy.reshape(nx, naux * ny).T).reshape(i1 - i0, nx, nx)
        del z_oo, z_vv

        if pprpa.multi == "s":
            prod_vv = prod_vv + prod_vv.transpose(0, 2, 1)
            prod_oo = prod_oo + prod_oo.transpose(0, 2, 1)
        else:
            prod_vv = prod_vv - prod_vv.transpose(0, 2, 1)
            prod_oo = prod_oo - prod_oo.transpose(0, 2, 1)
        # rotate upper-half to lower-half matrix
        prod_oo = prod_oo.transpose(0, 2, 1)
        prod_oo[:, cp.arange(nocc), cp.arange(nocc)] *= 1.0 / np.sqrt(2)
        prod_vv = prod_vv.transpose(0, 2, 1)
        prod_vv[:, cp.arange(nvir), cp.arange(nvir)] *= 1.0 / np.sqrt(2)

        mv_prod[i0:i1, : pprpa.oo_dim] = prod_oo[:, tri_row_o, tri_col_o]
        mv_prod[i0:i1, pprpa.oo_dim :] = prod_vv[:, tri_row_v, tri_col_v]
        del prod_oo, prod_vv

    # orbital energy contribution
    orb_sum_oo = mo_energy[None, :nocc] + mo_energy[:nocc, None]
    orb_sum_oo = orb_sum_oo[tri_row_o, tri_col_o]
    orb_sum_vv = mo_energy[None, nocc:] + mo_energy[nocc:, None]
    orb_sum_vv = orb_sum_vv[tri_row_v, tri_col_v]
    orb_sum = cp.concatenate((orb_sum_oo, orb_sum_vv)) - 2.0 * pprpa.mu
    # hole-hole block has a factor -1
    orb_sum[: pprpa.oo_dim] *= -1.0
    mv_prod += orb_sum * tri_vec

    return mv_prod


def _pprpa_subspace_diag(pprpa, ntri, tri_vec, tri_vec_sig, mv_prod):
    """Diagonalize ppRPA matrix in the trial vector subspace.

    Parameters
    ----------
    pprpa : ppRPA_Davidson
        pprpa object
    ntri : int
        number of trial vectors
    tri_vec : cupy ndarray
        trial vector
    tri_vec_sig : double ndarray
        signature of trial vectors
    mv_prod : cupy ndarray
        product of ppRPA matrix and trial vector

    Returns
    -------
    first_state : int
        index of the first desired state
    v_tri : double ndarray
        eigenvector in the trial vector subspace
    """
    # get ppRPA matrix and metric matrix in subspace
    m_tilde = cp.matmul(tri_vec[:ntri], mv_prod[:ntri].T).get()
    w_tilde = np.zeros_like(m_tilde)
    for i in range(ntri):
        if inner_product(tri_vec[i], tri_vec[i], pprpa.oo_dim) > 0:
            w_tilde[i, i] = 1
        else:
            w_tilde[i, i] = -1

    # diagonalize subspace matrix
    alphar, _, beta, _, v_tri, _, _ = scipy.linalg.lapack.dggev(
        m_tilde, w_tilde, compute_vl=0)
    e_tri = alphar / beta
    v_tri = v_tri.T  # Fortran matrix to Python order

    if pprpa.channel == "pp":
        # sort eigenvalues and eigenvectors by ascending order
        idx = e_tri.argsort()
        e_tri = e_tri[idx]
        v_tri = v_tri[idx, :]

        # re-order all states by signs, first hh then pp
        sig = np.zeros(shape=[ntri], dtype=int)
        for i in range(ntri):
            if np.sum(v_tri[i] * tri_vec_sig[:ntri] * v_tri[i]) > 0:
                sig[i] = 1
            else:
                sig[i] = -1

        hh_index = np.where(sig < 0)[0]
        pp_index = np.where(sig > 0)[0]
        e_tri_hh = e_tri[hh_index]
        e_tri_pp = e_tri[pp_index]
        e_tri[:len(hh_index)] = e_tri_hh
        e_tri[len(hh_index):] = e_tri_pp
        v_tri_hh = v_tri[hh_index]
        v_tri_pp = v_tri[pp_index]
        v_tri[:len(hh_index)] = v_tri_hh
        v_tri[len(hh_index):] = v_tri_pp

        # get only two-electron addition energy
        first_state=len(hh_index)
        pprpa.exci = e_tri[first_state:first_state+pprpa.nroot]
    else:
        # sort eigenvalues and eigenvectors by descending order
        idx = e_tri.argsort()[::-1]
        e_tri = e_tri[idx]
        v_tri = v_tri[idx, :]

        # re-order all states by signs, first pp then hh
        sig = np.zeros(shape=[ntri], dtype=int)
        for i in range(ntri):
            if np.sum(v_tri[i] * tri_vec_sig[:ntri] * v_tri[i]) > 0:
                sig[i] = 1
            else:
                sig[i] = -1

        hh_index = np.where(sig < 0)[0]
        pp_index = np.where(sig > 0)[0]
        e_tri_hh = e_tri[hh_index]
        e_tri_pp = e_tri[pp_index]
        e_tri[:len(pp_index)] = e_tri_pp
        e_tri[len(pp_index):] = e_tri_hh
        v_tri_hh = v_tri[hh_index]
        v_tri_pp = v_tri[pp_index]
        v_tri[:len(pp_index)] = v_tri_pp
        v_tri[len(pp_index):] = v_tri_hh

        # get only two-electron removal energy
        first_state=len(pp_index)
        pprpa.exci = e_tri[first_state:first_state+pprpa.nroot]

    return first_state, v_tri


def _pprpa_expand_space(
        pprpa, first_state, tri_vec, tri_vec_sig, mv_prod, v_tri):
    """Expand trial vector space in Davidson algorithm.

    Args:
        pprpa (ppRPA_Davidson): ppRPA_Davidson object.
        first_state (int): index of first particle-particle or hole-hole state.
        tri_vec (cupy ndarray): trial vector.
        tri_vec_sig (double array): signature of trial vector.
        mv_prod (cupy ndarray): product matrix of ppRPA matrix and trial vector.
        v_tri (double ndarray): eigenvector of subspace matrix.

    Returns:
        conv (bool): if Davidson algorithm is converged.
        ntri (int): updated number of trial vectors.
    """
    nocc, nvir = pprpa.nocc, pprpa.nvir
    mo_energy = cp.asarray(pprpa.mo_energy)
    nroot = pprpa.nroot
    exci = pprpa.exci
    max_vec = pprpa.max_vec
    residue_thresh = pprpa.residue_thresh

    is_singlet = 1 if pprpa.multi == "s" else 0

    tri_row_o, tri_col_o = cp.tril_indices(nocc, is_singlet-1)
    tri_row_v, tri_col_v = cp.tril_indices(nvir, is_singlet-1)

    # take only nRoot vectors, starting from first pp/hh channel
    tmp = cp.asarray(v_tri[first_state:(first_state+nroot)])

    # get the eigenvectors in the original space
    ntri = v_tri.shape[0]
    pprpa.xy = cp.matmul(tmp, tri_vec[:ntri])

    # compute residue vectors
    residue = cp.matmul(tmp, mv_prod[:ntri])
    for i in range(nroot):
        residue[i][:pprpa.oo_dim] -= -exci[i] * pprpa.xy[i][:pprpa.oo_dim]
        residue[i][pprpa.oo_dim:] += -exci[i] * pprpa.xy[i][pprpa.oo_dim:]

    # check convergence
    conv_record = np.zeros(shape=[nroot], dtype=bool)
    max_residue = 0
    for i in range(nroot):
        max_residue = max(max_residue, float(abs(residue[i]).max()))
        conv_record[i] = True if len(
            residue[i][abs(residue[i]) > residue_thresh]) == 0 else False
    nconv = conv_record.sum()
    print("max residue = %.6e" % max_residue)
    if nconv == nroot:
        return True, ntri

    orb_sum_oo = mo_energy[None, : nocc] + mo_energy[: nocc, None] - 2.0 * pprpa.mu
    orb_sum_oo = orb_sum_oo[tri_row_o, tri_col_o]
    orb_sum_vv = mo_energy[None, nocc:] + mo_energy[nocc:, None] - 2.0 * pprpa.mu
    orb_sum_vv = orb_sum_vv[tri_row_v, tri_col_v]

    # Schmidt orthogonalization
    ntri_old = ntri
    for iroot in range(nroot):
        if conv_record[iroot]:
            continue

        # convert residuals
        residue[iroot][:pprpa.oo_dim] /= -(exci[iroot] - orb_sum_oo)
        residue[iroot][pprpa.oo_dim:] /= (exci[iroot] - orb_sum_vv)

        for ivec in range(ntri):
            # compute product between new vector and old vector
            inp = -inner_product(residue[iroot], tri_vec[ivec], pprpa.oo_dim)
            # eliminate parallel part
            if tri_vec_sig[ivec] < 0:
                inp = -inp
            residue[iroot] += inp * tri_vec[ivec]

        # add a new trial vector
        if len(residue[iroot][abs(residue[iroot]) > residue_thresh]) > 0:
            if pprpa._compact_subspace is False:
                assert ntri <= max_vec, "Davidson expansion failed!"
            inp = float(inner_product(residue[iroot], residue[iroot], pprpa.oo_dim))
            tri_vec_sig[ntri] = 1 if inp > 0 else -1
            tri_vec[ntri] = residue[iroot] / np.sqrt(abs(inp))
            ntri = ntri + 1

    conv = True if ntri_old == ntri else False
    return conv, ntri


def _pprpa_compact_space(pprpa, first_state, tri_vec, tri_vec_sig, mv_prod, v_tri):
    """Generate new trial vectors from non-converged eigenvectors.

    Parameters
    ----------
    pprpa : ppRPA_Davidson
        ppRPA object
    first_state : int
        index of the first desired state
    tri_vec : cupy ndarray
        trial vector, will be overwritten
    tri_vec_sig : double ndarray
        signature of trial vectors, will be overwritten
    mv_prod : cupy ndarray
        product of ppRPA matrix and trial vector, will be overwritten
    v_tri : double ndarray
        eigenvector in the trial vector subspace

    Returns
    -------
    ntri : ntri
        number of trail vectors
    """
    print("Compacting subspace...")
    if pprpa.channel == "pp":
        ntri = min(pprpa.nroot * 4, pprpa.vv_dim)
    else:
        ntri = min(pprpa.nroot * 4, pprpa.oo_dim)
    ntri_old = v_tri.shape[0]

    # recombines trial vector for the "best" ntri subspace vectors
    # v_tri is the coefficient from old to new trial space
    tmp = cp.asarray(v_tri[first_state:(first_state+ntri)])
    tri_vec[:ntri] = cp.matmul(tmp, tri_vec[:ntri_old])
    mv_prod[:ntri] = cp.matmul(tmp, mv_prod[:ntri_old])

    tri_vec_sig[:ntri] = np.zeros(shape=[ntri], dtype=np.double)
    for i in range(ntri):
        if inner_product(tri_vec[i], tri_vec[i], pprpa.oo_dim) > 0:
            tri_vec_sig[i] = 1
        else:
            tri_vec_sig[i] = -1

    # orthonormalize
    for i in range(ntri):
        for j in range(i):
            norm_j = inner_product(tri_vec[j], tri_vec[j], pprpa.oo_dim)
            inp = inner_product(tri_vec[j], tri_vec[i], pprpa.oo_dim) / norm_j
            tri_vec[i] -= tri_vec[j] * inp
            mv_prod[i] -= mv_prod[j] * inp
        inp = inner_product(tri_vec[i], tri_vec[i], pprpa.oo_dim)
        tri_vec[i] /= cp.sqrt(abs(inp))
        mv_prod[i] /= cp.sqrt(abs(inp))

    return ntri


class ppRPA_Davidson(pprpa_davidson_cpu.ppRPA_Davidson):
    """Spin-restricted ppRPA with the Davidson algorithm on one GPU.

    Takes a closed-shell mean-field object (PySCF or gpu4pyscf) instead of nocc, mo_energy and Lpq,
    and computes the density-fitting integrals of the active space on the GPU, as
    lib_pprpa.gpu.pprpa_direct.ppRPA_direct. Results are numpy arrays as in
    lib_pprpa.pprpa_davidson.ppRPA_Davidson.
    """
    def __init__(
            self, mf, nocc_act=None, nvir_act=None, auxbasis=None, channel="pp", nroot=5,
            max_vec=500, max_iter=100, trial="identity", residue_thresh=1.0e-7,
            print_thresh=0.1, with_dip=False, checkpoint_file=None):
        # active space, as lib_pprpa.pyscf_util.get_pyscf_input_mol_r
        nmo = len(mf.mo_energy)
        nocc = mf.mol.nelectron // 2
        nvir = nmo - nocc
        nocc_act = nocc if nocc_act is None else min(nocc, nocc_act)
        nvir_act = nvir if nvir_act is None else min(nvir, nvir_act)
        mo_energy = cp.asnumpy(mf.mo_energy)[nocc - nocc_act:nocc + nvir_act]
        mo_dip = calculate_dipole_moment_MO(mf, nocc_act, nvir_act) if with_dip else None

        pprpa_davidson_cpu.ppRPA_Davidson.__init__(
            self, nocc_act, mo_energy, None, channel=channel, nroot=nroot, max_vec=max_vec,
            max_iter=max_iter, trial=trial, residue_thresh=residue_thresh,
            print_thresh=print_thresh, mo_dip=mo_dip, checkpoint_file=checkpoint_file)

        self.mol = mf.mol  # mol (or cell) object
        self._scf = mf  # mean-field object
        self.auxbasis = auxbasis  # auxiliary basis set for density fitting
        self.with_df = None  # density-fitting object
        self.nocc_fro = nocc - nocc_act  # number of frozen occupied orbitals

        return

    initialize_df = pprpa_direct_gpu.ppRPA_direct.initialize_df
    ao2mo = pprpa_direct_gpu.ppRPA_direct.ao2mo
    get_Lpq = pprpa_direct_gpu.ppRPA_direct.get_Lpq

    def kernel(self, multi):
        self.multi = multi
        self.check_parameter()

        if self.oLo is None or self.vLv is None:
            self.get_Lpq()
            self.oLo = cp.ascontiguousarray(self.Lpq[:, :self.nocc, :self.nocc].transpose(1, 0, 2))
            self.vLo = cp.ascontiguousarray(self.Lpq[:, self.nocc:, :self.nocc].transpose(1, 0, 2))
            self.oLv = cp.ascontiguousarray(self.Lpq[:, :self.nocc, self.nocc:].transpose(1, 0, 2))
            self.vLv = cp.ascontiguousarray(self.Lpq[:, self.nocc:, self.nocc:].transpose(1, 0, 2))
            self.Lpq = None

        self.dump_flags()
        self.check_memory()
        start_clock("ppRPA Davidson: %s" % multi)
        kernel(pprpa=self)
        stop_clock("ppRPA Davidson: %s" % multi)
        if self.multi == "s":
            self.exci_s = self.exci.copy()
            self.xy_s = self.xy.copy()
        else:
            self.exci_t = self.exci.copy()
            self.xy_t = self.xy.copy()
        self.exci = self.xy = None
        return

    def contraction(self, tri_vec):
        return _pprpa_contraction(self, tri_vec)


class ppRPA_Davidson_gamma(ppRPA_Davidson):
    """Spin-restricted ppRPA with the Davidson algorithm on one GPU, for Gamma-point supercells.

    Same as ppRPA_Davidson, with the Gaussian density fitting (GDF) of gpu4pyscf.
    """
    def __init__(
            self, mf, nocc_act=None, nvir_act=None, auxbasis=None, channel="pp", nroot=5,
            max_vec=500, max_iter=100, trial="identity", residue_thresh=1.0e-7,
            print_thresh=0.1, with_dip=False, checkpoint_file=None):
        if abs(mf.kpt).max() > 1e-9:
            raise NotImplementedError
        warn_pbc2d_eri(mf)

        ppRPA_Davidson.__init__(
            self, mf, nocc_act=nocc_act, nvir_act=nvir_act, auxbasis=auxbasis, channel=channel,
            nroot=nroot, max_vec=max_vec, max_iter=max_iter, trial=trial,
            residue_thresh=residue_thresh, print_thresh=print_thresh, with_dip=with_dip,
            checkpoint_file=checkpoint_file)

        return

    initialize_df = pprpa_direct_gpu.ppRPA_direct_gamma.initialize_df
    ao2mo = pprpa_direct_gpu.ppRPA_direct_gamma.ao2mo
