"""Unit tests for utility functions in dolphindes.util."""

import numpy as np
import scipy.sparse as sp

from dolphindes.util import Projectors


def test_Projectors():
    ## test validate_projector
    struct = sp.csc_array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    size = struct.size
    numP = 2
    Plist = []
    for i in range(numP):
        Plist.append(struct.copy())
        Plist[-1].data = np.random.randint(1, 8, size=size)
        print(Plist[-1].todense())

    Proj = Projectors(Plist, struct)

    test1 = sp.csc_array([[0, 0, 0], [0, 0, 1], [1, 0, 0]])

    assert Proj.validate_projector(test1), (
        "validate_projector false negative for sparser array."
    )

    test2 = sp.csc_array([[1, 1, 0], [0, 0, 1], [1, 0, 0]])

    assert not Proj.validate_projector(test2), "validate_projector false positive."

    test2[0, 0] = 0
    assert not Proj.validate_projector(test2), (
        "validate_projector conflated explicit zeros and sparsity structure."
    )


def test_Pdata_column_stack_sparser_projectors():
    # Non-diagonal Pstruct; each projector stores only part of it (one stores an
    # explicit zero). The Pdata columns must still have Pstruct.size entries, in
    # Pstruct's data order, with zeros where a projector has no entry.
    n = 4
    rows = [0, 1, 2, 3, 2, 3]
    cols = [0, 1, 2, 3, 0, 1]
    struct = sp.csr_array((np.ones(6), (rows, cols)), shape=(n, n))
    P1 = sp.csr_array(([2.0, 3.0], ([0, 1], [0, 1])), shape=(n, n))  # diagonal part only
    P2 = sp.csr_array(([1j, -1.0], ([2, 3], [0, 1])), shape=(n, n))  # off-diagonal only
    P3 = sp.csr_array(([5.0, 0.0], ([2, 3], [2, 3])), shape=(n, n))  # explicit zero
    Proj = Projectors([P1, P2, P3], struct)
    Pdata = Proj.get_Pdata_column_stack()
    assert Pdata.shape == (struct.size, 3)

    S = sp.csr_array(Proj.Pstruct)
    S_rows = np.repeat(np.arange(n), np.diff(S.indptr))
    for j, P in enumerate([P1, P2, P3]):
        dense = P.toarray()
        np.testing.assert_array_equal(Pdata[:, j], dense[S_rows, S.indices])

    # set/get round trip
    new = np.arange(struct.size * 3).reshape(struct.size, 3) * (1 + 0.5j)
    Proj.set_Pdata_column_stack(new.copy())
    np.testing.assert_array_equal(Proj.get_Pdata_column_stack(), new)
