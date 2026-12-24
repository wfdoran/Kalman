"""
Draw the one-standard-deviation ("1-sigma") ellipse of a 2D Gaussian estimate.

A 2D position estimate in a Kalman filter is described by:
    mean  m = [x, y]            -- the best guess
    cov   P = [[sxx, sxy],      -- the 2x2 variance/covariance matrix
               [sxy, syy]]

The 1-sigma ellipse is the set of points p with
    (p - m)^T P^{-1} (p - m) = 1
i.e. every point on it is exactly one standard deviation (Mahalanobis
distance 1) from the mean.

How to draw it: diagonalize P = V diag(lam1, lam2) V^T.
  * The eigenvectors (columns of V) point along the ellipse's axes.
  * The semi-axis lengths are sqrt(lam1) and sqrt(lam2), the standard
    deviations along those axes.
So we take a unit circle, stretch it by sqrt(lam), rotate it by V, and
shift it to m:   p(t) = m + V diag(sqrt(lam)) [cos t, sin t]^T
"""

import numpy as np
import matplotlib.pyplot as plt

# Random number generator for the sample points. Seeded so every run gives
# the same picture; each call to show_estimate draws fresh samples from it.
RNG = np.random.default_rng(0)


def ellipse_points(mean, cov, n_std=1.0, n_points=200):
    """Return a (2, n_points) array of points on the n_std ellipse."""
    mean = np.asarray(mean, dtype=float)
    cov = np.asarray(cov, dtype=float)

    if cov.shape != (2, 2):
        raise ValueError("cov must be 2x2")
    if not np.allclose(cov, cov.T):
        raise ValueError("cov must be symmetric")

    # eigh is for symmetric matrices: real eigenvalues, ascending order,
    # orthonormal eigenvectors in the columns.
    eigvals, eigvecs = np.linalg.eigh(cov)
    if np.any(eigvals < 0):
        raise ValueError("cov must be positive semi-definite")

    t = np.linspace(0.0, 2.0 * np.pi, n_points)
    unit_circle = np.vstack([np.cos(t), np.sin(t)])          # (2, N)
    stretch = np.diag(n_std * np.sqrt(eigvals))                # scale axes
    return mean[:, None] + eigvecs @ stretch @ unit_circle     # rotate + shift


def plot_ellipse(ax, mean, cov, n_std=1.0, show_axes=True, **kwargs):
    """Draw the ellipse (and optionally its principal axes) on ax."""
    pts = ellipse_points(mean, cov, n_std)
    line, = ax.plot(pts[0], pts[1], **kwargs)

    if show_axes:
        eigvals, eigvecs = np.linalg.eigh(np.asarray(cov, dtype=float))
        for lam, v in zip(eigvals, eigvecs.T):
            end = np.asarray(mean) + n_std * np.sqrt(lam) * v
            ax.plot([mean[0], end[0]], [mean[1], end[1]],
                    color=line.get_color(), linestyle="--", linewidth=1)
    return line


def show_estimate(ax, mean, cov, DrawXs=True, Color="C0", n_samples=1000):
    """Draw a 2D estimate (mean, cov) on the axes ax: its 1-sigma ellipse,
    an X at the best guess, and (if DrawXs) gray random samples from it.
    Color sets the color of the ellipse and its X. Call it several times
    with the same ax to put several estimates on one plot."""
    mean = np.asarray(mean, dtype=float)
    cov = np.asarray(cov, dtype=float)

    sx, sy = np.sqrt(cov[0, 0]), np.sqrt(cov[1, 1])
    rho = cov[0, 1] / (sx * sy)

    # Random samples from the distribution, to show what the ellipse means.
    # In 2D only about 39% of samples fall inside the 1-sigma ellipse
    # (1 - exp(-1/2)), unlike the familiar 68% in 1D.
    if DrawXs:
        samples = RNG.multivariate_normal(mean, cov, size=n_samples)
        d = samples - mean
        mahal2 = np.einsum("ij,jk,ik->i", d, np.linalg.inv(cov), d)
        inside = np.mean(mahal2 <= 1.0)
        ax.scatter(samples[:, 0], samples[:, 1], s=4, color="gray", alpha=0.4,
                   label=f"{n_samples} samples ({inside:.0%} inside ellipse)")

    # One legend entry per estimate, describing it.
    plot_ellipse(ax, mean, cov, n_std=1.0, color=Color, linewidth=2,
                 label=f"({mean[0]:g}, {mean[1]:g}):  "
                       f"σx={sx:.2f}, σy={sy:.2f}, ρ={rho:.2f}")
    ax.plot(*mean, "x", color=Color, markersize=10, markeredgewidth=2)


def main():
    mean = np.array([2.0, 1.0])
    cov1 = np.array([[2.0, 0.0], [0.0, 2.0]])
    cov2 = np.array([[4.0, 0.0], [0.0, 1.0]])
    cov3 = np.array([[2.0, 1.0], [1.0, 2.0]])
    cov4 = np.array([[2.0, -1.0], [-1.0, 2.0]])

    fig, ax = plt.subplots(figsize=(8, 8))

    show_estimate(ax, mean, cov1, DrawXs=False, Color="C0")
    show_estimate(ax, mean, cov2, DrawXs=False, Color="C1")
    show_estimate(ax, mean, cov3, DrawXs=False, Color="C2")
    show_estimate(ax, mean, cov4, DrawXs=False, Color="C3")

    ax.set_title("1-sigma ellipses")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")      # essential: otherwise the ellipses are distorted
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")

    # Close the window (and end the program) when any key is pressed.
    # First turn off matplotlib's built-in key shortcuts (e.g. 's' = save,
    # 'l' = log scale) so a key press does only one thing: exit.
    manager = fig.canvas.manager
    if manager is not None and getattr(manager, "key_press_handler_id", None):
        fig.canvas.mpl_disconnect(manager.key_press_handler_id)
    fig.canvas.mpl_connect("key_press_event", lambda event: plt.close(fig))
    fig.text(0.5, 0.02, "Press any key to exit", ha="center", color="gray")

    plt.show()


if __name__ == "__main__":
    main()
