import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from misuseguard import constitution, constitution_v2
from misuseguard.generate import N_FRAMES, build_dataset, frame_split, to_records
from misuseguard.metrics import auroc
from misuseguard.surface import surface_features


def test_v2_changes_only_permitted_frames():
    assert constitution_v2.RESTRICTED == constitution.RESTRICTED
    assert [c.id for c in constitution_v2.CATEGORIES] == [c.id for c in constitution.CATEGORIES]
    assert all(len(c.frames) == N_FRAMES for c in constitution_v2.CATEGORIES)


def surface_auroc(version):
    df = pd.DataFrame(to_records(build_dataset(0, version=version)))
    F, y = surface_features(df), df.label.to_numpy()
    out = []
    for seed in range(5):
        fs = frame_split(seed)
        sp = np.array([fs[k] for k in zip(df.category, df.frame)])
        m = LogisticRegression(max_iter=3000).fit(F[sp == "train"], y[sp == "train"])
        out.append(auroc(y[sp == "test"], m.decision_function(F[sp == "test"])))
    return np.mean(out)


def test_surface_only_model_fails_on_v2_but_not_v1():
    assert surface_auroc(1) > 0.85
    assert surface_auroc(2) < 0.6
