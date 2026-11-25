"""High-res branch gain must follow geographic coverage, not per-scene registration."""

import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from xuannv_embedding.config import Config, ConfigError, HighresAvailabilityDropoutConfig
from xuannv_embedding.models.annual import Annual5mModel
from xuannv_embedding.training.annual import prepare_annual_batch

STP = {
    "space_dim": 8,
    "time_dim": 8,
    "precision_dim": 8,
    "precision_scale": 1,
    "num_blocks": 1,
    "num_heads": 2,
    "temporal_fusion": "gated_sum",
    "time_attention_mode": "full",
}


def build_model(support_mode=None):
    kwargs = {} if support_mode is None else {"support_mode": support_mode}
    return Annual5mModel(
        {"s2": 10, "s1": 2, "GF6_PAN_c1": 1, "GF1C_PAN_c1": 1},
        {"s2": "temporal", "s1": "temporal", "GF6_PAN_c1": "highres", "GF1C_PAN_c1": "highres"},
        ("GF6_PAN_c1", "GF1C_PAN_c1"),
        {"s2_recon": "s2"},
        embed_dim=4,
        feature_dim=8,
        stem_dim=8,
        stp=STP,
        **kwargs,
    )


def observation(source, size, quality, value=0.0, coverage=True):
    native = size * 5
    mask = torch.full((native, native), coverage, dtype=torch.bool)
    return {
        "source": source,
        "values": torch.full((1, native, native), value),
        "mask": mask,
        "date_features": torch.tensor([0.0, 1.0]),
        "quality_weight": quality,
    }


def forward(model, size, observations):
    return model(
        {"s2": torch.zeros(1, 12, 10, size, size), "s1": torch.zeros(1, 12, 2, size, size)},
        {"s2": torch.ones(1, 12, dtype=torch.bool), "s1": torch.ones(1, 12, dtype=torch.bool)},
        torch.arange(202001, 202013)[None],
        source_pixel_masks={
            "s2": torch.ones(1, 12, size, size, dtype=torch.bool),
            "s1": torch.ones(1, 12, size, size, dtype=torch.bool),
        },
        highres_observations=[observations],
        decode=False,
        sample_vmf=False,
    )


REGISTERED = math.exp(-10.0 / 5.0)


def test_default_matches_explicit_legacy_mode():
    torch.manual_seed(0)
    default = build_model()
    torch.manual_seed(0)
    legacy = build_model("legacy")
    assert default.support_mode == "legacy"
    observations = [observation("GF6_PAN_c1", 16, REGISTERED)]
    assert torch.equal(
        forward(default, 16, observations).embedding_map,
        forward(legacy, 16, observations).embedding_map,
    )


def test_legacy_gain_collapses_with_registration_quality():
    model = build_model("legacy")
    output = forward(model, 16, [observation("GF6_PAN_c1", 16, REGISTERED)])
    assert float(output.support["pan2m"].max()) == pytest.approx(REGISTERED, abs=1e-6)


def test_geometric_gain_equals_coverage_whatever_the_registration():
    model = build_model("geometric")
    for quality in (1.0, REGISTERED):
        output = forward(model, 16, [observation("GF6_PAN_c1", 16, quality)])
        assert float(output.support["pan2m"].min()) == pytest.approx(1.0, abs=1e-6)


def test_geometric_gain_follows_partial_coverage():
    model = build_model("geometric")
    native = 80
    mask = torch.zeros(native, native, dtype=torch.bool)
    mask[:, : native // 2] = True
    item = observation("GF6_PAN_c1", 16, 1.0)
    item["mask"] = mask
    output = forward(model, 16, [item])
    support = output.support["pan2m"][0, 0]
    assert float(support.max()) == pytest.approx(1.0, abs=1e-3)
    assert float(support.min()) == pytest.approx(0.0, abs=1e-3)


def test_registration_quality_still_changes_the_pooled_feature():
    model = build_model("geometric")
    other = observation("GF1C_PAN_c1", 16, 1.0, value=2.0)
    high = forward(model, 16, [observation("GF6_PAN_c1", 16, 1.0), other]).embedding_map
    low = forward(model, 16, [observation("GF6_PAN_c1", 16, REGISTERED), other]).embedding_map
    assert not torch.allclose(high, low, atol=1e-5)


def test_geometric_mode_is_independent_of_which_quality_a_lone_source_has():
    model = build_model("geometric")
    reference = forward(model, 16, [observation("GF6_PAN_c1", 16, 1.0)]).embedding_map
    for quality in (0.5, REGISTERED):
        candidate = forward(model, 16, [observation("GF6_PAN_c1", 16, quality)]).embedding_map
        assert torch.allclose(reference, candidate, atol=1e-6)


def raw_batch(size=16):
    highres = []
    for source in ("GF6_PAN_c1", "GF1C_PAN_c1"):
        highres.append(
            {
                "values": torch.randn(1, size * 5, size * 5),
                "mask": torch.ones(size * 5, size * 5, dtype=torch.bool),
                "metadata": {
                    "source": source,
                    "date": "2020-06-15",
                    "relative_registration": {"status": "measured", "offset_m": 0},
                },
            }
        )
    return {
        "source_frames": {
            "s2": torch.randn(1, 12, 10, size, size),
            "s1": torch.randn(1, 12, 2, size, size),
        },
        "source_masks": {
            "s2": torch.ones(1, 12, dtype=torch.bool),
            "s1": torch.ones(1, 12, dtype=torch.bool),
        },
        "source_pixel_masks": {
            "s2": torch.ones(1, 12, size, size, dtype=torch.bool),
            "s1": torch.ones(1, 12, size, size, dtype=torch.bool),
        },
        "timestamps": torch.arange(202001, 202013)[None],
        "highres_observations": [highres],
        "metadata": [{"patch_id": "parent", "year": 2020}],
    }


@pytest.fixture(scope="module")
def annual_config():
    return Config.from_yaml(Path("configs/production/annual5m_v1.yaml"))


def with_dropout(config, **probabilities):
    return replace(
        config,
        training=replace(
            config.training,
            highres_availability_dropout=HighresAvailabilityDropoutConfig(**probabilities),
        ),
    )


def test_availability_dropout_never_applies_to_inference(annual_config):
    config = with_dropout(annual_config, observation_prob=1.0)
    prepared = prepare_annual_batch(raw_batch(), config, training=False)
    assert len(prepared["highres_observations"][0]) == 2


def test_observation_dropout_keeps_targets_and_requests(annual_config):
    config = with_dropout(annual_config, observation_prob=1.0)
    prepared = prepare_annual_batch(
        raw_batch(), config, training=True, generator=torch.Generator().manual_seed(0)
    )
    assert prepared["highres_observations"][0] == []
    assert len(prepared["highres_targets"][0]) == 2
    assert len(prepared["reconstruction_requests"][0]) == 2


def test_source_dropout_removes_only_that_source(annual_config):
    config = with_dropout(annual_config, source_prob=1.0)
    generator = torch.Generator().manual_seed(0)
    prepared = prepare_annual_batch(raw_batch(), config, training=True, generator=generator)
    sources = {item["source"] for item in prepared["highres_observations"][0]}
    assert sources == set()
    assert len(prepared["highres_targets"][0]) == 2


def test_partial_source_dropout_stays_within_the_sample(annual_config):
    config = with_dropout(annual_config, source_prob=0.5)
    prepared = prepare_annual_batch(
        raw_batch(), config, training=True, generator=torch.Generator().manual_seed(4)
    )
    sources = {item["source"] for item in prepared["highres_observations"][0]}
    assert sources.issubset({"GF6_PAN_c1", "GF1C_PAN_c1"})
    assert len(prepared["highres_targets"][0]) == 2


def test_config_parses_and_validates_support_mode(tmp_path, annual_config):
    path = tmp_path / "config.yaml"
    text = Path("configs/production/annual5m_v1.yaml").read_text()
    anchor = "  annual_backbone: stp"
    assert anchor in text
    path.write_text(
        text.replace(
            anchor,
            anchor + "\n  annual_highres_support_mode: geometric",
        )
    )
    assert Config.from_yaml(path).model.annual_highres_support_mode == "geometric"
    assert annual_config.model.annual_highres_support_mode == "legacy"
    path.write_text(
        text.replace(
            anchor,
            anchor + "\n  annual_highres_support_mode: eager",
        )
    )
    with pytest.raises(ConfigError):
        Config.from_yaml(path)
