import pytest
import torch

from spf.filters.particle_dual_radio_nn_filter import PFSingleThetaDualRadioNN


class Observations:
    absolute = True

    def __init__(self):
        self.weights = torch.tensor(
            [
                [0.625, 0.375, 0.0, 0.0],
                [0.25, 0.375, 0.25, 0.125],
                [torch.nan, torch.nan, torch.nan, torch.nan],
                [0.625, 0.375, 0.0, 0.0],
            ],
            dtype=torch.float64,
        )
        self.reads = []

    def __len__(self):
        return len(self.weights)

    def get_inference_for_idx(self, idx):
        self.reads.append(idx)
        return [{"paired": self.weights[idx : idx + 1]}]


class FixedWeightsFilter(PFSingleThetaDualRadioNN):
    def update(self, z):
        self.weights.copy_(z)


@pytest.fixture
def settings():
    return {
        "mean": torch.tensor([[3.1, 0.0]], dtype=torch.float64),
        "std": torch.tensor([[0.28, 0.08]], dtype=torch.float64),
        "noise_std": torch.tensor([[0.11, 0.03]], dtype=torch.float64),
        "N": 4,
        "seed": 6,
    }


def expected_rows(settings, observations):
    # Replay the CPU noise draws with the installed Torch version. The two
    # systematic offsets at seed 6 fall on opposite sides of 0.5, selecting
    # ancestors [0, 0, 1, 1] and then [0, 0, 0, 1] for the 5:3 weights.
    generator = torch.Generator().manual_seed(settings["seed"])
    draws = [torch.randn(4, 2, generator=generator) for _ in range(5)]
    particles = settings["mean"] + draws[0] * settings["std"]
    particles[:, 0] = (particles[:, 0] + torch.pi) % (2 * torch.pi) - torch.pi
    uniform = torch.full((4,), 0.25, dtype=torch.float64)
    weighted = observations.weights[1]
    for noise, weights, ancestors in zip(
        draws[1:],
        (uniform, weighted, weighted, uniform),
        ([0, 0, 1, 1], slice(None), slice(None), [0, 0, 0, 1]),
        strict=True,
    ):
        theta, velocity = particles.T
        theta_noise, velocity_noise = (noise * settings["noise_std"]).T
        theta = (theta + velocity + theta_noise + torch.pi) % (2 * torch.pi) - torch.pi
        particles = torch.stack((theta, velocity + velocity_noise), dim=1)[ancestors]
        theta, velocity = particles.T
        bearing = torch.atan2(
            (weights * theta.sin()).sum(), (weights * theta.cos()).sum()
        )
        drift = (weights * velocity).sum()
        delta = (theta - bearing + torch.pi) % (2 * torch.pi) - torch.pi
        yield (
            torch.stack((bearing, drift)),
            torch.stack(
                (
                    (weights * delta * delta).sum(),
                    (weights * (velocity - drift) ** 2).sum(),
                )
            ),
            particles,
        )


@pytest.mark.parametrize("entrypoint", ["trajectory", "iter_trajectory"])
@pytest.mark.parametrize("steps", [None, 2, 0])
def test_trajectory_rows_match_seeded_reference(settings, entrypoint, steps):
    observations = Observations()
    pf = FixedWeightsFilter(observations)
    result = getattr(pf, entrypoint)(
        **settings, steps=steps, return_particles=True, debug=True
    )
    if entrypoint == "trajectory":
        assert isinstance(result, list)
    rows = list(result)
    expected = list(expected_rows(settings, observations))[:steps]
    assert len(rows) == len(expected)
    assert observations.reads == [idx for idx in range(len(expected)) for _ in range(2)]

    # Both earlier rows and the last row must survive mutation of the live state.
    pf.particles.zero_()
    for idx, (row, (mean, variance, particles)) in enumerate(
        zip(rows, expected, strict=True)
    ):
        assert row.keys() == {
            "mu",
            "var",
            "particles",
            "observation",
            "craft_theta",
            "P_theta",
        }
        torch.testing.assert_close(row["mu"], mean, rtol=0, atol=0)
        torch.testing.assert_close(row["var"], variance, rtol=0, atol=0)
        torch.testing.assert_close(row["particles"], particles, rtol=0, atol=0)
        torch.testing.assert_close(row["craft_theta"], mean[0], rtol=0, atol=0)
        torch.testing.assert_close(row["P_theta"], variance[0], rtol=0, atol=0)
        torch.testing.assert_close(
            row["observation"],
            observations.weights[idx],
            rtol=0,
            atol=0,
            equal_nan=True,
        )


def test_iterator_pulls_one_index_at_a_time_and_can_close(settings):
    pulled = []

    def accepted_indices():
        for idx in (3, 1, 0):
            pulled.append(idx)
            yield idx

    observations = Observations()
    stream = FixedWeightsFilter(observations).iter_trajectory(
        **settings, indices=accepted_indices()
    )
    assert pulled == observations.reads == []
    first = next(stream)
    assert pulled == observations.reads == [3]
    second = next(stream)
    assert pulled == observations.reads == [3, 1]
    stream.close()
    assert next(stream, None) is None
    assert pulled == observations.reads == [3, 1]

    reference = list(expected_rows(settings, observations))
    for row, (mean, variance, _) in zip((first, second), reference[:2], strict=True):
        assert row.keys() == {"mu", "var", "craft_theta", "P_theta"}
        torch.testing.assert_close(row["mu"], mean, rtol=0, atol=0)
        torch.testing.assert_close(row["var"], variance, rtol=0, atol=0)
