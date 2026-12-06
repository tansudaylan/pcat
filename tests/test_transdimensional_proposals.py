import h5py
import numpy as np
from PIL import Image

from pcat import sampling


def test_voigt_split_merge_run_records_proposal_durations(tmp_path):
    sampling.sample(
        typeexpr='fire', spectype=['voig'], strgexpo=1.0e5, spatdisttype=['line'],
        typeelem=['lghtlinevoig'], maxmgangdata=100.0 / (3600.0 * 180.0 / np.pi),
        numbsidecart=1, anlytype='spec', typeseed=0, typeseedelem=17, inittype='refr',
        truenumbelempop0=2, fittminmnumbelempop0=1, fittmaxmnumbelempop0=3,
        dicttrue={'typeelem': ['lghtlinevoig'], 'spectype': ['voig']},
        dictfitt={'typeelem': ['lghtlinevoig'], 'spectype': ['voig']},
        stdvpropelemfire=[5.0e-4, 5.0e-4, 2.0e-3, 2.0e-3], probspmr=0.3,
        numbswep=600, numbsamp=60, numbswepplot=100, boolmakeplot=False,
        boolmakeplotinit=False, makeanim=True,
        booldiag=False, typeverb=0, pathbase=str(tmp_path), strgcnfg='voigt_spmr',
    )

    path = tmp_path / 'pcat_runs' / 'voigt_spmr' / 'data' / 'outp' / 'voigt_spmr' / 'gdatmodi0000post.h5'
    with h5py.File(path, 'r') as file:
        proposal_types = file['listpostindxproptype'][()].ravel()
        durations = file['listpostchrototl'][()].ravel()
        log_acceptance = file['listpostaccplprb'][()].ravel()
        acceptance = file['listpostaccpprob'][()].ravel()
    # within, birth, death, split, and merge are exercised (jump is also on by default)
    assert {0, 1, 2, 3, 4} <= set(np.unique(proposal_types).astype(int))
    # per-sweep totals are durations [s], not clock readings
    assert np.all(durations > 0.) and np.all(durations < 1.)
    np.testing.assert_allclose(np.exp(np.minimum(log_acceptance, 0.)), acceptance)
    animation_path = tmp_path / 'pcat_runs' / 'voigt_spmr' / 'visuals' / 'post' / 'anim' / 'pcat_proposal_activity.gif'
    assert animation_path.is_file()
    with Image.open(animation_path) as animation:
        assert animation.n_frames > 1
