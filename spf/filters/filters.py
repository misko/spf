from functools import cache

import numpy as np
import torch
import tqdm
from filterpy.common import Q_discrete_white_noise

from spf.evaluation import calibration
from spf.filters.resample import systematic_resample
from spf.rf import pi_norm, reduce_theta_to_positive_y, torch_pi_norm_pi


@cache
def Q_discrete_white_noise_cached(**kwargs):
    return Q_discrete_white_noise(**kwargs)


@cache
def F_cached(dt):
    return np.eye(2) + np.array([[0, 1], [0, 0]]) * dt


def residual(a, b):
    # we are dealing in phi space here, not theta space
    # in phi space lets make sure we use the closer of the
    # two points
    return pi_norm(a - b)


"""
x = [ theta dtheta/dt ]
z = [ phi ]

F = [ [ 1 dt ],
      [ 0  1 ]]

h(x) = sin(x[0]) *  2 * pi  * (d/ wavelength )

H(x) = [ dh/dx_1 , dh/dx_2 ] = [ cos(x[0]) * 2 * pi (d/ wavelength ) , 0]

"""


"""
Convert a state (x) representing [ theta dtheta/dt ] into an observation of phi
given the spacing between antennas as a fraction of wavelength
"""


def h_phi_observation_from_theta_state(
    x, antenna_spacing_in_wavelengths, radio_array_angle_offset=0
):
    assert x.ndim == 2 and x.shape[0] == 2 and x.shape[1] == 1
    return np.array(
        [
            np.sin(x[0, 0] - radio_array_angle_offset)
            * 2
            * np.pi
            * antenna_spacing_in_wavelengths
        ]
    )


"""
Compute the derivative of the observation generated from state x (theta,dtheta/dt)
with respect to state variables (theta,dtheta/dt)
"""


def hjacobian_phi_observation_from_theta_state(
    x, antenna_spacing_in_wavelengths, radio_array_angle_offset=0
):
    assert x.ndim == 2 and x.shape[0] == 2 and x.shape[1] == 1
    return np.array(
        [
            [
                np.cos(x[0, 0] - radio_array_angle_offset)
                * 2
                * np.pi
                * antenna_spacing_in_wavelengths,
                0,
            ]
        ]
    )


def single_h_phi_observation_from_theta_state(x, antenna_spacing_in_wavelengths):
    assert x[0, 0] >= -np.pi / 2 and x[0, 0] <= np.pi / 2
    return h_phi_observation_from_theta_state(x, antenna_spacing_in_wavelengths)


def single_hjacobian_phi_observation_from_theta_state(
    x, antenna_spacing_in_wavelengths
):
    assert x[0, 0] >= -np.pi / 2 and x[0, 0] <= np.pi / 2
    return hjacobian_phi_observation_from_theta_state(x, antenna_spacing_in_wavelengths)


def paired_h_phi_observation_from_theta_state(
    x, antenna_spacing_in_wavelengths, radio_array_angle_offsets
):
    return np.vstack(
        [
            h_phi_observation_from_theta_state(
                x,
                antenna_spacing_in_wavelengths=antenna_spacing_in_wavelengths,
                radio_array_angle_offset=radio_array_angle_offsets[0],
            ),
            h_phi_observation_from_theta_state(
                x,
                antenna_spacing_in_wavelengths=antenna_spacing_in_wavelengths,
                radio_array_angle_offset=radio_array_angle_offsets[1],
            ),
        ]
    )


def paired_hjacobian_phi_observation_from_theta_state(
    x, antenna_spacing_in_wavelengths, radio_array_angle_offsets
):
    return np.vstack(
        [
            hjacobian_phi_observation_from_theta_state(
                x,
                antenna_spacing_in_wavelengths=antenna_spacing_in_wavelengths,
                radio_array_angle_offset=radio_array_angle_offsets[0],
            ),
            hjacobian_phi_observation_from_theta_state(
                x,
                antenna_spacing_in_wavelengths=antenna_spacing_in_wavelengths,
                radio_array_angle_offset=radio_array_angle_offsets[1],
            ),
        ]
    )


def pairedXY_h_phi_observation_from_theta_state(
    x, antenna_spacing_in_wavelengths, radio_array_angle_offsets
):
    rel_x, rel_y = x[0, 0] - x[4, 0], x[1, 0] - x[5, 0]
    target_theta = pi_norm(np.arctan2(rel_x, rel_y))
    two_state_theta_dtheta = np.array([[target_theta], [0]])
    return np.vstack(
        [
            h_phi_observation_from_theta_state(
                two_state_theta_dtheta,
                antenna_spacing_in_wavelengths=antenna_spacing_in_wavelengths,
                radio_array_angle_offset=radio_array_angle_offsets[0],
            ),
            h_phi_observation_from_theta_state(
                two_state_theta_dtheta,
                antenna_spacing_in_wavelengths=antenna_spacing_in_wavelengths,
                radio_array_angle_offset=radio_array_angle_offsets[1],
            ),
        ]
    )


def pairedXY_hjacobian_phi_observation_from_theta_state(
    x, antenna_spacing_in_wavelengths, radio_array_angle_offsets
):
    rel_x, rel_y = x[0, 0] - x[4, 0], x[1, 0] - x[5, 0]
    target_theta = pi_norm(np.arctan2(rel_x, rel_y))
    # print("Target", target_theta)
    two_state_theta_dtheta = np.array([[target_theta], [0]])
    two_state_jacobian = np.vstack(
        [
            hjacobian_phi_observation_from_theta_state(
                two_state_theta_dtheta,
                antenna_spacing_in_wavelengths=antenna_spacing_in_wavelengths,
                radio_array_angle_offset=radio_array_angle_offsets[0],
            ),
            hjacobian_phi_observation_from_theta_state(
                two_state_theta_dtheta,
                antenna_spacing_in_wavelengths=antenna_spacing_in_wavelengths,
                radio_array_angle_offset=radio_array_angle_offsets[1],
            ),
        ]
    )
    d2 = rel_x**2 + rel_y**2
    dtheta_drel_x = rel_y / d2
    dtheta_drel_y = -rel_x / d2
    dphi0_dtheta = two_state_jacobian[0, 0]
    dphi1_dtheta = two_state_jacobian[1, 0]
    jacobian = np.zeros((2, 6))
    jacobian[0, 0] = dphi0_dtheta * dtheta_drel_x  #  * drel_x/dx
    jacobian[0, 1] = dphi0_dtheta * dtheta_drel_y  # * drel_y/dy
    jacobian[1, 0] = dphi1_dtheta * dtheta_drel_x  # * drel_x/dx
    jacobian[1, 1] = dphi1_dtheta * dtheta_drel_y  # * drel_y/dy
    # print("jacobian",jacobian)
    return jacobian


class SPFFilter:
    def __init__(self, ds):
        self.ds = ds

    """
    Given an idx return the known state : i.e. RX position
    """

    def our_state(self, idx):
        return None

    """
    Given current RX known state, time difference and noise level
    """

    def predict(self, our_state, dt, noise_std) -> None:
        pass

    """
    Given an idx use the internally
    """

    def update(self) -> None:
        pass

    """
    Given an idx return the observation at that point
    """

    def observation(self, idx):
        pass

    """
    Given a trajectory compute metrics over it
    """

    def metrics(self, trajectory):
        pass

    def setup(self, initial_conditions):
        pass

    def posterior_to_mu_var(self, posterior):
        return {"var": None, "mu": None}

    """
    Iterate over the dataset and generate a trajectory
    """

    def trajectory(self, initial_conditions={}, dt=1.0, noise_std=0.01):
        self.setup(initial_conditions)
        trajectory = []
        for idx in range(len(self.ds)):
            prior = self.predict(
                dt=dt,
                noise_std=noise_std,
                our_state=self.our_state(idx),
            )

            posterior = self.update(prior=prior, observation=self.observation(idx))

            trajectory.append(self.posterior_to_mu_var(posterior))

        return {"trajectory": trajectory}


def theta_sigma(trajectory):
    """Per-timestep sigma on theta, in radians.

    The particle filters set ``P_theta`` on every trajectory entry. The EKFs only
    do so under ``debug=True``, but they always carry the full covariance as
    ``var``, and ``P_theta`` is just ``var[0, 0]`` there -- so sigma is available
    for every theta filter without touching the debug gate.

    Both are VARIANCES; sigma is the square root. Raises if neither is present:
    the six theta families all provide one, so a miss is a programming error and
    is far better surfaced by the smoke test than by a silent NaN column
    discovered after a 40-minute sweep.
    """
    out = []
    for entry in trajectory:
        if "P_theta" in entry:
            var = np.asarray(entry["P_theta"], dtype=np.float64).reshape(-1)[0]
        elif "var" in entry:
            v = np.asarray(entry["var"], dtype=np.float64)
            # EKF: (n, n) covariance. PF: already reduced to a per-dim vector.
            var = v[0, 0] if v.ndim == 2 else v.reshape(-1)[0]
        else:
            raise KeyError(
                "trajectory entry carries neither 'P_theta' nor 'var'; cannot "
                "score calibration for this filter"
            )
        out.append(var)
    var = np.asarray(out, dtype=np.float64)
    # A non-positive variance is "no uncertainty reported", not sigma=0. Map it
    # to NaN explicitly -- calibration drops non-finite sigma, and sqrt of a
    # negative would arrive there anyway but via a RuntimeWarning per run.
    return np.where(var > 0, np.sqrt(np.where(var > 0, var, 1.0)), np.nan)


def _calibration_metrics(pred_theta, ground_truth_theta, trajectory):
    """Scalar calibration block, in the frame the caller already paired.

    Scalars only. ``spf/evaluation/aggregate.py`` calls ``float()`` on every
    metric, so a list or an array here raises TypeError and takes the whole
    filter family out of the report. Emission is unconditional for the same
    reason: a key present on only some runs is silently dropped by the
    aggregator's ``dropped_metrics`` path, which looks identical to "the filter
    was fine".
    """
    sigma = theta_sigma(trajectory)
    pred = np.asarray(pred_theta, dtype=np.float64)
    truth = np.asarray(ground_truth_theta, dtype=np.float64)
    bands = calibration.coverage(pred, truth, sigma, ks=(1, 2, 3))
    return {
        # std(z): 1.0 calibrated, >1 overconfident. This is what H3 tests.
        "calib_std_z": calibration.calibration_ratio(pred, truth, sigma),
        "calib_cov1": bands[0]["measured"],
        "calib_cov2": bands[1]["measured"],
        "calib_cov3": bands[2]["measured"],
        # timesteps with a finite, positive sigma -- the denominator above, and
        # not the same as len(trajectory) when a filter reports no uncertainty
        "calib_n": float(bands[0]["n"]),
    }


def single_radio_mse_theta_metrics(trajectory, ground_truth_thetas):
    if len(trajectory) == 0:
        return {}
    pred_theta = torch.tensor(np.hstack([x["theta"] for x in trajectory]))
    ground_truth_reduced_theta = torch.as_tensor(
        reduce_theta_to_positive_y(ground_truth_thetas)
    )
    assert ground_truth_reduced_theta.shape[0] >= pred_theta.shape[0]
    ground_truth_reduced_theta = ground_truth_reduced_theta[: pred_theta.shape[0]]
    assert pred_theta.ndim == 1 and ground_truth_reduced_theta.ndim == 1
    metrics = {
        "mse_single_radio_theta": (
            (torch_pi_norm_pi(ground_truth_reduced_theta - pred_theta) ** 2)
            .mean()
            .item()
        )
    }
    metrics.update(
        _calibration_metrics(pred_theta, ground_truth_reduced_theta, trajectory)
    )
    return metrics


def dual_radio_mse_theta_metrics(trajectory, craft_ground_truth_thetas):
    # Guard the empty case as the single-radio sibling does; without it np.hstack
    # on an empty list raises and the run dies instead of reporting no metrics.
    if len(trajectory) == 0:
        return {}
    pred_theta = torch.tensor(np.hstack([x["craft_theta"] for x in trajectory]))
    assert pred_theta.ndim == 1 and craft_ground_truth_thetas.ndim == 1
    assert craft_ground_truth_thetas.shape[0] >= pred_theta.shape[0]
    craft_ground_truth_thetas = craft_ground_truth_thetas[: pred_theta.shape[0]]
    metrics = {
        "mse_craft_theta": (
            torch_pi_norm_pi(craft_ground_truth_thetas - pred_theta) ** 2
        )
        .mean()
        .item()
    }
    metrics.update(
        _calibration_metrics(pred_theta, craft_ground_truth_thetas, trajectory)
    )
    return metrics


class ParticleFilter(SPFFilter):
    # set True in subclasses whose state dim 0 is a wrapped angle (theta filters);
    # XY/position filters must leave this False.
    dim0_is_angular = False

    def fix_particles(self):
        return self.particles

    def trajectory(
        self,
        mean,
        std,
        N=128,
        noise_std=None,
        return_particles=False,
        debug=False,
        seed=0,
        steps=None,
        progress_bar=False,
    ):
        return list(
            self.iter_trajectory(
                mean=mean,
                std=std,
                N=N,
                noise_std=noise_std,
                return_particles=return_particles,
                debug=debug,
                seed=seed,
                steps=steps,
                progress_bar=progress_bar,
            )
        )

    def iter_trajectory(
        self,
        mean,
        std,
        N=128,
        noise_std=None,
        return_particles=False,
        debug=False,
        seed=0,
        steps=None,
        progress_bar=False,
        *,
        indices=None,
    ):
        """Yield estimates in observation order with one persistent filter state."""
        if indices is not None and steps is not None:
            raise ValueError("specify either steps or indices")

        self.generator = torch.Generator()
        self.generator.manual_seed(seed)
        # Resampling needs its own stream. Before this existed it read numpy's
        # process-global RNG, so `seed` did not actually determine the run.
        self.np_rng = np.random.default_rng(seed)
        self.particles = create_gaussian_particles_xy(
            mean, std, N, generator=self.generator
        )
        self.fix_particles()
        self.weights = torch.ones((N,), dtype=torch.float64) / N
        # self.weights = torch.ones((N,), dtype=torch.float32) / N
        if indices is None:
            indices = range(len(self.ds) if steps is None else steps)
        if progress_bar:
            indices = tqdm.tqdm(indices)
        for idx in indices:
            self.predict(
                dt=1.0,
                noise_std=noise_std,
                our_state=self.our_state(idx),
            )
            self.fix_particles()

            z = self.observation(idx)
            if z.isfinite().all():
                self.update(z)

                # resample if too few effective particles
                if neff(self.weights) < N / 2:
                    indexes = torch.as_tensor(
                        systematic_resample(self.weights.numpy(), rng=self.np_rng)
                    )
                    resample_from_index(self.particles, self.weights, indexes)

            if self.dim0_is_angular:
                mu, var = estimate_angular_dim0(self.particles, self.weights)
            else:
                mu, var = estimate(self.particles, self.weights)

            result = {"var": var, "mu": mu}
            if return_particles:
                result["particles"] = self.particles.clone()
            if debug:
                result["observation"] = self.observation(idx)
            yield result


# @torch.jit.script
def create_gaussian_particles_xy(
    mean: torch.Tensor, std: torch.Tensor, N: int, generator
):
    assert mean.ndim == 2 and mean.shape[0] == 1
    assert std.ndim == 2 and std.shape[0] == 1
    return mean + (torch.randn(N, mean.shape[1], generator=generator) * std)


@torch.jit.script
def theta_phi_to_bins(theta_phi: torch.Tensor, nbins: int):
    if isinstance(theta_phi, float):
        return int(nbins * (theta_phi + torch.pi) / (2 * torch.pi)) % nbins
    return (nbins * (theta_phi + torch.pi) / (2 * torch.pi)).to(torch.long) % nbins


@torch.jit.script
def theta_phi_to_p_vec(thetas, phis, full_p):
    theta_bin = theta_phi_to_bins(thetas, nbins=full_p.shape[0])
    phi_bin = theta_phi_to_bins(phis, nbins=full_p.shape[1])
    return torch.take(full_p[:, phi_bin], theta_bin)


# @torch.jit.script
def add_noise(particles: torch.Tensor, noise_std: torch.Tensor, generator):
    particles[:] += (
        torch.randn(particles.shape, generator=generator) * noise_std
    )  # theta_noise=0.1, theta_dot_noise=0.001


@torch.jit.script
def resample_from_index(particles, weights, indexes):
    particles[:] = particles[indexes]
    weights.fill_(1.0 / len(weights))
    weights /= torch.sum(weights)  # normalize


@torch.jit.script
def neff(weights: torch.Tensor):
    return 1.0 / torch.sum(torch.square(weights))


@torch.jit.script
def weighted_mean(inputs: torch.Tensor, weights: torch.Tensor):
    return torch.sum(weights * inputs, dim=0) / weights.sum()


@torch.jit.script
def estimate(particles: torch.Tensor, weights: torch.Tensor):
    # mean = torch.mean(self.particles, weights=self.weights, axis=0)
    # var = torch.mean((self.particles - mean) ** 2, weights=self.weights, axis=0)
    mean = weighted_mean(particles, weights.reshape(-1, 1))
    var = weighted_mean((particles - mean) ** 2, weights.reshape(-1, 1))
    return mean, var


@torch.jit.script
def estimate_angular_dim0(particles: torch.Tensor, weights: torch.Tensor):
    """estimate() for filters whose state dim 0 is a wrapped angle.

    Arithmetic averaging of wrapped angles collapses to ~0 when the particle
    cloud straddles the +-pi seam; use the circular (phasor) mean instead, and
    a wrapped second moment for the variance.
    """
    mean = weighted_mean(particles, weights.reshape(-1, 1))
    w = weights.reshape(-1)
    wsum = w.sum()
    sin_m = (w * torch.sin(particles[:, 0])).sum() / wsum
    cos_m = (w * torch.cos(particles[:, 0])).sum() / wsum
    mean_theta = torch.atan2(sin_m, cos_m)
    mean = mean.clone()
    mean[0] = mean_theta
    var = weighted_mean((particles - mean) ** 2, weights.reshape(-1, 1))
    dev = torch.remainder(particles[:, 0] - mean_theta + torch.pi, 2 * torch.pi) - torch.pi
    var = var.clone()
    var[0] = (w * dev * dev).sum() / wsum
    return mean, var


@torch.jit.script
def theta_phi_to_p(theta, phi, full_p):
    theta_bins = full_p.shape[0]
    phi_bins = full_p.shape[1]
    theta_bin = int(theta_bins * (theta + torch.pi) / (2 * torch.pi)) % theta_bins
    phi_bin = int(phi_bins * (phi + torch.pi) / (2 * torch.pi)) % phi_bins
    return full_p[theta_bin, phi_bin]


@torch.jit.script
def fix_particles_single(particles):
    # this is required! because we need to flip the velocity of theta
    while torch.abs(particles[:, 0]).max() > torch.pi / 2:
        mask = torch.abs(particles[:, 0]) > torch.pi / 2
        particles[mask, 0] = (
            torch.sign(particles[mask, 0]) * torch.pi - particles[mask, 0]
        )
        particles[mask, 1] *= -1
    return particles
