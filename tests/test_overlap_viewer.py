"""Exercise the overlap viewer's NPZ input and restricted-spin channel."""

import numpy as np

from cp2k_spm_tools.postprocess import overlap


def test_overlap_viewer_reads_npz(tmp_path):
    path = tmp_path / "overlap.npz"
    matrix = np.array([[0.75, 0.25], [0.25, 0.75]])
    np.savez(
        path,
        metadata=[{"nspin_g1": 1, "nspin_g2": 1, "homo_i_g2": [0]}],
        overlap_matrix_s0s0=matrix,
        energies_g1_s0=[-1.2, 0.8],
        energies_g2_s0=[-1.4, 1.0],
        orb_indexes_g2_s0=[1, 2],
    )
    data = overlap.load_overlap_npz(path)
    (channel,) = overlap.match_and_reduce_spin_channels(data["overlap_matrix"])
    np.testing.assert_array_equal(channel, matrix)
    np.testing.assert_array_equal(data["energies_g1"][0], [-1.2, 0.8])
    np.testing.assert_array_equal(data["orb_indexes_g2"][0], [1, 2])
