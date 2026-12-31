"""Annual texture supervision must never enter the production embedding path."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from test_annual_model import annual_config, model_forward, raw_batch

from xuannv_embedding.config import Config, ConfigError
from xuannv_embedding.data.annual_dataset import AnnualObservationDataset
from xuannv_embedding.export.annual import export_annual_batches
from xuannv_embedding.training.annual import prepare_annual_batch
from xuannv_embedding.training.annual_data import annual_dataset
from xuannv_embedding.training.checkpoint import load_training_checkpoint, save_training_checkpoint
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


def prepare(raw, config):
    return prepare_annual_batch(
        raw, config, training=True, generator=torch.Generator().manual_seed(9)
    )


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


def test_texture_uses_local_contrast_and_excludes_nodata(config, raw):
    item = raw["highres_observations"][0][-1]
    assert item["metadata"]["source"].startswith("JL")
    raw["highres_observations"] = [[item]]
    values = item["values"].zero_()
    values[:, :, 1:16:2] = 1
    values[:, :, 17::2] = 3
    item["mask"][:4, :4] = False
    values[:, :4, :4] = float("nan")
    target = prepare(raw, config)["highres_targets"]
    assert target["mask"].shape == target["values"].shape == (1, 16, 16)
    assert not target["mask"][0, :2, :2].any()
    assert target["mask"][0, 2:].all()
    assert torch.isfinite(target["values"]).all()
    assert target["values"][0, 4, 12] > target["values"][0, 4, 3]


@pytest.mark.parametrize("source", ["GF", "JL"])
def test_texture_alone_trains_both_head_and_bottleneck(config, raw, source):
    system = build_training_system(config)
    items = raw["highres_observations"][0]
    raw["highres_observations"] = [[x for x in items if x["metadata"]["source"].startswith(source)]]
    batch = prepare(raw, config)
    assert "highres_observations" not in batch and "reconstruction_requests" not in batch
    losses = system(batch)
    assert losses["texture_patches"] == 1
    assert losses["texture"] > 0
    torch.testing.assert_close(losses["texture_weighted"], 0.1 * losses["texture"])
    torch.testing.assert_close(
        losses["total"],
        losses["recon"] + losses["uniformity_weighted"] + losses["texture_weighted"],
    )
    losses["texture_weighted"].backward()
    for layer in (system.criterion.texture.head[0], system.model.bottleneck.proj):
        assert torch.isfinite(layer.weight.grad).all() and layer.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("case", ["empty", "unresolved", "offset", "sparse_pan", "flat"])
def test_unusable_texture_keeps_lowres_loss_and_zero_head_gradients(config, raw, case):
    item = raw["highres_observations"][0][0]
    assert item["metadata"]["source"].startswith("GF")
    raw["highres_observations"] = [[]] if case == "empty" else [[item]]
    if case == "unresolved":
        item["metadata"]["relative_registration"]["status"] = "unresolved"
    elif case == "offset":
        item["metadata"]["relative_registration"]["offset_m"] = 10
    elif case == "sparse_pan":
        item["metadata"]["valid_fraction"] = 0.49
    elif case == "flat":
        item["values"].zero_()
    system = build_training_system(config)
    losses = system(prepare(raw, config))
    assert losses["texture_patches"] == losses["texture"] == 0
    assert losses["recon_s1_recon"] > 0 and losses["recon_s2_recon"] > 0
    torch.testing.assert_close(losses["total"], losses["recon"] + losses["uniformity_weighted"])
    losses["total"].backward()
    assert system.model.bottleneck.proj.weight.grad.abs().sum() > 0
    for parameter in system.criterion.texture.parameters():
        assert parameter.grad is not None and not parameter.grad.any()


def test_texture_checkpoint_restores_head_optimizer_and_lowres_export(config, raw, tmp_path):
    system = build_training_system(config)
    optimizer = torch.optim.AdamW(system.parameters())
    system(prepare(raw, config))["total"].backward()
    optimizer.step()
    path = tmp_path / "state.pt"
    schema = config.model.sensor_channels
    save_training_checkpoint(
        path,
        model=system.model,
        criterion=system.criterion,
        optimizer=optimizer,
        scheduler=None,
        epoch=0,
        config_sha256="a" * 64,
        git_sha="b" * 40,
        source_schema=schema,
        regions=["national2020"],
    )
    resumed = build_training_system(config)
    restored = torch.optim.AdamW(resumed.parameters())
    load_training_checkpoint(
        path,
        model=resumed.model,
        criterion=resumed.criterion,
        optimizer=restored,
        expected_config_sha256="a" * 64,
        expected_source_schema=schema,
        expected_regions=["national2020"],
    )
    first = system.criterion.texture.head[0].weight
    second = resumed.criterion.texture.head[0].weight
    assert torch.equal(first, second)
    assert torch.equal(optimizer.state[first]["exp_avg"], restored.state[second]["exp_avg"])
    raw["metadata"][0]["output_grid"] = {
        "shape": [32, 32],
        "spacing_m": 5,
        "crs": "EPSG:32650",
        "transform": [5, 0, 500000, 0, -5, 4000000],
    }
    with_hr = export_annual_batches(
        system.model, [raw], tmp_path / "full", config=config, device="cpu"
    )
    raw["highres_observations"] = [[]]
    low = export_annual_batches(resumed.model, [raw], tmp_path / "low", config=config, device="cpu")
    with np.load(with_hr[0]) as full, np.load(low[0]) as exported:
        np.testing.assert_array_equal(full["embedding"], exported["embedding"])
        assert exported["validity_mask"].all()
        assert not exported["ms5m_weighted_support"].any()
        assert not exported["pan2m_weighted_support"].any()
