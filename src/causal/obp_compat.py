"""Compatibility wrapper for loading obp.dataset.OpenBanditDataset on pandas 3.x.

obp==0.5.7 calls ``self.item_context.drop(columns=[...], axis=1)`` in
``OpenBanditDataset.pre_process``, which raises ``ValueError`` on pandas >= 3.0.
Subclassing and overriding ``pre_process`` follows obp's documented extension
contract without mutating installed site-packages.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


def load_open_bandit_dataset(
    behavior_policy: str,
    campaign: str,
    data_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load ZOZOTOWN Open Bandit Dataset feedback via obp cleanly on pandas 3.x."""
    from obp.dataset import OpenBanditDataset

    class _CompatOpenBanditDataset(OpenBanditDataset):
        def pre_process(self) -> None:
            user_cols = self.data.columns.str.contains("user_feature")
            self.context = pd.get_dummies(
                self.data.loc[:, user_cols], drop_first=True
            ).to_numpy(dtype=np.float64)
            item_feature_0 = self.item_context["item_feature_0"].to_frame()
            item_feature_cat = self.item_context.drop(
                columns=["item_id", "item_feature_0"]
            ).apply(LabelEncoder().fit_transform)
            self.action_context = pd.concat(
                objs=[item_feature_cat, item_feature_0], axis=1
            ).to_numpy(dtype=np.float64)

    resolved_path = Path(data_path) if data_path is not None else None
    ds = _CompatOpenBanditDataset(
        behavior_policy=behavior_policy,
        campaign=campaign,
        data_path=resolved_path,
    )
    return ds.obtain_batch_bandit_feedback()
