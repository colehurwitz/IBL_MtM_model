import os
import numpy as np
import pytest

from loader.base import BaseDataset
from loader.make_loader import make_loader


def _make_sparse_trial(n_time: int = 2, n_space: int = 1):
    # CSR-format sparse representation of a single binned-spike trial.
    data = np.array([1.0], dtype=np.float32)
    indices = np.array([0], dtype=np.int64)
    indptr = np.zeros(n_time + 1, dtype=np.int64)
    indptr[1:] = 1
    shape = np.array([n_time, n_space], dtype=np.int64)

    return {
        "spikes_sparse_data": data,
        "spikes_sparse_indices": indices,
        "spikes_sparse_indptr": indptr,
        "spikes_sparse_shape": shape,
        "behavior": np.array([0.5], dtype=np.float32),
        "eid": "test-eid",
    }


@pytest.fixture
def ibl_trial_samples():
    return [_make_sparse_trial() for _ in range(3)]


def test_base_dataset_ibl_preprocess(ibl_trial_samples):
    dataset = BaseDataset(
        dataset=ibl_trial_samples,
        target="behavior",
        max_time_length=2,
        max_space_length=1,
        load_meta=False,
        dataset_name="ibl",
        stitching=False,
    )

    assert len(dataset) == 3

    item = dataset[0]
    assert item["spikes_data"].shape == (2, 1)
    assert item["time_attn_mask"].shape == (2,)
    assert item["space_attn_mask"].shape == (1,)
    assert item["target"].shape == (1,)
    assert item["eid"] == "test-eid"
    # A single spike (value 1.0) is densified; its position may vary but the
    # total spike count is preserved.
    assert np.isclose(float(np.asarray(item["spikes_data"]).sum()), 1.0)


def test_make_loader_yields_expected_batches(ibl_trial_samples):
    loader = make_loader(
        dataset=ibl_trial_samples,
        batch_size=2,
        target="behavior",
        max_time_length=2,
        max_space_length=1,
        load_meta=False,
        dataset_name="ibl",
        stitching=False,
        shuffle=False,
    )

    batches = list(loader)
    assert len(batches) == 2
    first = batches[0]
    assert first["spikes_data"].shape == (2, 2, 1)
    assert first["time_attn_mask"].shape == (2, 2)
    assert first["space_attn_mask"].shape == (2, 1)
    assert first["target"].shape == (2, 1)


@pytest.mark.integration
@pytest.mark.skipif(
    not os.environ.get("IBL_INTEGRATION_TESTS"),
    reason="set IBL_INTEGRATION_TESTS=1 to run the IBL dataset download test",
)
def test_ibl_dataset_download(tmp_path):
    from datasets import load_dataset

    dataset = load_dataset(
        "ibl-foundation-model/671c7ea7-6726-4fbe-adeb-f89c2c8e489b_aligned",
        streaming=True,
    )

    assert "train" in dataset
    assert dataset["train"] is not None
