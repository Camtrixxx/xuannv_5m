"""Annual texture supervision must never enter the production embedding path."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml
from test_annual_model import annual_config, model_forward, raw_batch

from xuannv_embedding.config import Config, ConfigError
from xuannv_embedding.data.annual_dataset import AnnualObservationDataset
from xuannv_embedding.training.annual import prepare_annual_batch
from xuannv_embedding.training.annual_data import annual_dataset
from xuannv_embedding.training.cli import build_training_system
from xuannv_embedding.utils.manifest import ManifestRecord, write_manifest

V6 = Path("configs/production/annual5m_32m_v6.yaml")


@pytest.fixture
def config():
    base = Config.from_yaml(V6)
    return replace(
        base,
        model=replace(
            base.model,
            annual_feature_dim=8,
            stem_dim=8,
            stp=replace(base.model.stp, space_dim=8, time_dim=8, num_blocks=1, num_heads=2),
        ),
        training=replace(
            base.training,
            compile=False,
            input_masking=replace(base.training.input_masking, spatial_block_size=4),
        ),
    )


@pytest.fixture
def raw():
    torch.manual_seed(7)
    batch = raw_batch()
    for item in batch["highres_observations"][0]:
        item["metadata"]["valid_fraction"] = 1.0
    return batch


@pytest.mark.parametrize(
    "invalid",
    [
        {"highres_visible_targets": False},
        {"highres_visible_weight": 0.25},
        {"highres_availability_dropout": {"source_prob": 0.2, "observation_prob": 0.2}},
    ],
)
def test_texture_config_rejects_conflicting_highres_objectives(tmp_path, invalid):
    document = yaml.safe_load(V6.read_text())
    document["training"].update(invalid)
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(document))
    with pytest.raises(ConfigError, match="texture"):
        Config.from_yaml(path)


def test_inference_never_reads_highres_statistics_or_rasters(config, tmp_path, monkeypatch):
    manifest = tmp_path / "2020.train.manifest.jsonl"
    dataset_config = replace(config.data.datasets[0], manifest_path=manifest)
    parent = "32650:400:2800"
    (tmp_path / "summary.json").write_text(
        json.dumps({"training_ready": True, "data_root": str(tmp_path)})
    )
    (tmp_path / "statistics").mkdir()
    schemas, observations = {}, {}
    for name, spec in config.model.input_sources.items():
        n = spec.channels
        schemas[name] = {"channels": n, "role": spec.role}
        stats = {"fit_split": "train", "mean": [0] * n, "std": [1] * n}
        path = tmp_path / "statistics" / f"{name}_stats.json"
        path.write_text(json.dumps(stats) if spec.role == "temporal" else "unreadable")
        observations[name] = [
            {
                "source": name,
                "parent_key": parent,
                "path": f"{name}.tif",
                "date": "2020-01-01",
                "channels": n,
                "height": 16,
                "width": 16,
            }
        ]
    (tmp_path / "sources.json").write_text(json.dumps(schemas))
    record = ManifestRecord(
        patch_id=parent,
        region=dataset_config.region,
        sources={name: [items[0]["path"]] for name, items in observations.items()},
        grid={"parent_key": parent},
        provenance={"year": 2020, "observations": observations},
    )
    write_manifest(manifest, [record], months=[f"2020-{i:02d}" for i in range(1, 13)])

    def read_temporal(self, item):
        assert item["source"] in {"s1", "s2"}
        return torch.ones(item["channels"], 16, 16), torch.ones(16, 16, dtype=torch.bool)

    monkeypatch.setattr(AnnualObservationDataset, "_read", read_temporal)
    dataset = annual_dataset(config, dataset_config, inference_only=True)
    sample = dataset[0]
    assert set(dataset.statistics) == set(sample["source_frames"]) == {"s1", "s2"}
    assert sample["highres_observations"] == []
    assert all(mask.sum() == 1 for mask in sample["source_masks"].values())


@torch.no_grad()
def test_texture_embedding_and_decoders_depend_only_on_low_resolution(config, raw):
    model = build_training_system(config).model.eval()
    assert not any(name.startswith("highres_") for name, _ in model.named_parameters())
    batch = prepare_annual_batch(raw, config, training=False)
    assert not {"highres_observations", "highres_targets", "reconstruction_requests"} & batch.keys()
    reference = model_forward(model, batch)
    assert reference.embedding_map.shape == (1, 1, 64, 32, 32)
    assert reference.validity_mask.all()
    for source, values in raw["source_frames"].items():
        assert reference.reconstructions[f"{source}_recon"].shape == values.shape

    # Simulate an older client explicitly supplying preprocessed native inputs.
    legacy = prepare_annual_batch(raw, annual_config(), training=False)
    for observations in ([], legacy["highres_observations"][0]):
        batch["highres_observations"] = [observations]
        batch["reconstruction_requests"] = legacy["reconstruction_requests"]
        output = model_forward(model, batch)
        assert torch.equal(reference.embedding_map, output.embedding_map)
        assert torch.equal(reference.validity_mask, output.validity_mask)
        assert not output.support["ms5m"].any() and not output.support["pan2m"].any()
        assert output.highres_reconstructions == [[]]
        for name, prediction in reference.reconstructions.items():
            assert torch.equal(prediction, output.reconstructions[name])

    for source in ("s1", "s2"):
        frames = dict(batch["source_frames"])
        frames[source] = torch.zeros_like(frames[source])
        changed = model_forward(model, dict(batch, source_frames=frames))
        assert not torch.equal(reference.embedding_map, changed.embedding_map)
