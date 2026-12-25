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


def show_estimate(ax, mean, cov, DrawXs=True, Color="C0", Name=None,
                  DrawAxes=True, Legend=True, n_samples=1000):
    """Draw a 2D estimate (mean, cov) on the axes ax: its 1-sigma ellipse,
    an X at the best guess, and (if DrawXs) gray random samples from it.
    Color sets the color of the ellipse and its X. Call it several times
    with the same ax to put several estimates on one plot. Name, if given,
    starts the estimate's legend entry. DrawAxes=False leaves out the
    dashed axis lines and Legend=False leaves out the legend entry, which
    keeps plots with many ellipses readable."""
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
    label = (f"({mean[0]:.2f}, {mean[1]:.2f}):  "
             f"σx={sx:.2f}, σy={sy:.2f}, ρ={rho:.2f}")
    if Name:
        label = f"{Name} {label}"
    if not Legend:
        label = "_nolegend_"     # matplotlib skips labels starting with "_"
    plot_ellipse(ax, mean, cov, n_std=1.0, show_axes=DrawAxes, color=Color,
                 linewidth=2, label=label)
    ax.plot(*mean, "x", color=Color, markersize=10, markeredgewidth=2)


def kalman_update(mean1, cov1, mean2, cov2):
    """Combine two estimates of the same 2D position.

    mean1, cov1 -- current estimate (the filter's prediction)
    mean2, cov2 -- new estimate from a sensor (the measurement and its noise)
    Returns mean3, cov3 -- the combined best guess.

    This is the Kalman filter update step for a sensor that measures the
    position directly (measurement matrix H = I):
        K     = cov1 (cov1 + cov2)^-1        Kalman gain
        mean3 = mean1 + K (mean2 - mean1)    move toward the sensor by K
        cov3  = (I - K) cov1                 the result is more certain
    K weighs the two estimates by their uncertainty: if the sensor is very
    accurate (cov2 small) then K is near I and mean3 is near mean2; if the
    sensor is very noisy (cov2 large) then K is near 0 and mean3 stays near
    mean1. In 1D this is mean3 = (s2^2 m1 + s1^2 m2) / (s1^2 + s2^2).
    """
    mean1 = np.asarray(mean1, dtype=float)
    cov1 = np.asarray(cov1, dtype=float)
    mean2 = np.asarray(mean2, dtype=float)
    cov2 = np.asarray(cov2, dtype=float)

    S = cov1 + cov2                      # covariance of the difference
    K = np.linalg.solve(S, cov1).T       # = cov1 S^-1, without forming S^-1
    mean3 = mean1 + K @ (mean2 - mean1)
    cov3 = (np.eye(2) - K) @ cov1
    cov3 = (cov3 + cov3.T) / 2           # remove round-off asymmetry
    return mean3, cov3


def kalman_predict(mean, cov, delta, Q):
    """Move the estimate by an intended step.

    mean, cov -- current estimate
    delta     -- the intended move (delta_x, delta_y)
    Q         -- 2x2 covariance of the error in the move (how far off the
                 actual move may be from the intended one)
    Returns the predicted mean and cov after the move.

    This is the Kalman filter predict step  P' = F P F^T + Q  with F = I,
    since a move just shifts the position:
        new_mean = mean + delta
        new_cov  = cov + Q
    The covariances add because the actual position is the old position
    (error cov) plus the actual move (error Q), and those two errors are
    independent. Every move makes the estimate less certain, even one
    that starts out perfectly known (cov = 0).

    Q is where the problem-dependent modeling goes, e.g.
        Q = q * t * I          random walk: variance grows with time t
        Q = k * |delta| * I    odometry: variance grows with distance moved
    """
    mean = np.asarray(mean, dtype=float)
    cov = np.asarray(cov, dtype=float)
    return mean + np.asarray(delta, dtype=float), cov + np.asarray(Q, dtype=float)


def apriltag_cov(r, phi, sigma_range, sigma_bearing):
    """Covariance of a robot position computed from an AprilTag reading.

    r             -- range from the robot to the tag
    phi           -- bearing from the robot to the tag, as a field angle
                     in radians (robot heading + angle seen by the camera)
    sigma_range   -- standard deviation of the range error
    sigma_bearing -- standard deviation of the bearing error, in radians

    The range error moves the computed position along the line of sight;
    the bearing error moves it across the line of sight, by r * angle.
    So in coordinates lined up with the line of sight the covariance is
    diag(sigma_range^2, (r sigma_bearing)^2), and we rotate it by phi:
        R = Rot(phi) diag(sigma_range^2, (r sigma_bearing)^2) Rot(phi)^T
    """
    c, s = np.cos(phi), np.sin(phi)
    rot = np.array([[c, -s], [s, c]])
    return rot @ np.diag([sigma_range**2, (r * sigma_bearing)**2]) @ rot.T


def apriltag_reading(true_pos, tag, range_frac, sigma_bearing, rng):
    """Simulate an AprilTag reading. Returns the robot position z computed
    from the reading and its covariance R.

    The camera measures the range and bearing to the tag. Here the range
    error grows with distance (standard deviation range_frac * range) and
    the bearing error has standard deviation sigma_bearing (radians).
    The robot then works out where it must be: the tag's known position,
    minus the measured range along the measured bearing.
    """
    tag = np.asarray(tag, dtype=float)
    diff = tag - np.asarray(true_pos, dtype=float)
    r = np.hypot(*diff)                       # true range
    phi = np.arctan2(diff[1], diff[0])        # true bearing
    r_meas = r + rng.normal(0.0, range_frac * r)
    phi_meas = phi + rng.normal(0.0, sigma_bearing)
    z = tag - r_meas * np.array([np.cos(phi_meas), np.sin(phi_meas)])
    # The robot knows only the measured values, so it uses them for R.
    R = apriltag_cov(r_meas, phi_meas, range_frac * r_meas, sigma_bearing)
    return z, R


def draw_field(ax, tags):
    """Draw the 12 ft x 12 ft FTC field (inches, origin at the center)
    and the AprilTags as black squares."""
    ax.plot([-72, 72, 72, -72, -72], [-72, -72, 72, 72, -72], "k-",
            linewidth=2)
    tags = np.asarray(tags, dtype=float)
    ax.plot(tags[:, 0], tags[:, 1], "ks", markersize=8, label="AprilTag")
    ax.set_xlim(-80, 80)
    ax.set_ylim(-80, 80)


def finish_plot(fig, ax, title, legend_loc="upper left", units=""):
    """Label the axes, show the window, and wait for a key press to exit."""
    ax.set_title(title)
    ax.set_xlabel(f"x {units}".strip())
    ax.set_ylabel(f"y {units}".strip())
    ax.set_aspect("equal")      # essential: otherwise the ellipses are distorted
    ax.grid(True, alpha=0.3)
    ax.legend(loc=legend_loc)
    wait_for_key(fig)


def wait_for_key(fig):
    """Show the window, and wait for a key press to close it."""
    # Close the window (and end the program) when any key is pressed.
    # First turn off matplotlib's built-in key shortcuts (e.g. 's' = save,
    # 'l' = log scale) so a key press does only one thing: exit.
    manager = fig.canvas.manager
    if manager is not None and getattr(manager, "key_press_handler_id", None):
        fig.canvas.mpl_disconnect(manager.key_press_handler_id)
    fig.canvas.mpl_connect("key_press_event", lambda event: plt.close(fig))
    #fig.text(0.5, 0.02, "Press any key to exit", ha="center", color="gray")

    plt.show()


def example1():
    """Four different covariances, to show how P shapes the ellipse."""
    mean1 = np.array([2.0, 2.0])
    mean2 = np.array([2.0, 6.0])
    mean3 = np.array([6.0, 2.0])
    mean4 = np.array([6.0, 6.0])
    cov1 = np.array([[2.0, 0.0], [0.0, 2.0]])
    cov2 = np.array([[4.0, 0.0], [0.0, 1.0]])
    cov3 = np.array([[2.0, 1.0], [1.0, 2.0]])
    cov4 = np.array([[2.0, -1.0], [-1.0, 2.0]])

    fig, ax = plt.subplots(figsize=(8, 8))

    show_estimate(ax, mean1, cov1, DrawXs=False, Color="C0")
    show_estimate(ax, mean2, cov2, DrawXs=False, Color="C1")
    show_estimate(ax, mean3, cov3, DrawXs=False, Color="C2")
    show_estimate(ax, mean4, cov4, DrawXs=False, Color="C3")

    finish_plot(fig, ax, "1-sigma ellipses")


def example2():
    """One Kalman update: current estimate + sensor reading -> new estimate."""
    mean1 = np.array([2.0, 2.0])                 # current estimate:
    cov1 = np.array([[4.0, 1.0], [1.0, 1.0]])    #   unsure in x
    mean2 = np.array([4.0, 3.5])                 # sensor reading:
    cov2 = np.array([[1.0, -0.5], [-0.5, 3.0]])  #   unsure in y

    mean3, cov3 = kalman_update(mean1, cov1, mean2, cov2)

    fig, ax = plt.subplots(figsize=(8, 8))
    show_estimate(ax, mean1, cov1, DrawXs=False, Color="C0", Name="current")
    show_estimate(ax, mean2, cov2, DrawXs=False, Color="C1", Name="sensor")
    show_estimate(ax, mean3, cov3, DrawXs=False, Color="C2", Name="updated")
    finish_plot(fig, ax, "Kalman filter update")


def example3():
    """A full Kalman filter: alternate moves (predict) and sensor readings
    (update) while tracking a simulated robot."""
    # The moves we command, one per step.
    moves = np.array([[2.0, 0.0], [2.0, 0.5], [2.0, 1.0], [1.5, 1.5],
                      [0.5, 2.0], [-0.5, 2.0], [-1.5, 1.5], [-2.0, 0.5]])

    k_move = 0.1                       # move error: variance per unit moved
    R = np.array([[0.3, 0.0],          # sensor noise: better in x than in y
                  [0.0, 1.0]])

    # The filter's starting guess: wrong by about (0.8, -0.6) and unsure.
    mean = np.array([0.8, -0.6])
    cov = np.array([[2.0, 0.0], [0.0, 2.0]])

    # The simulated truth, which the filter never sees directly.
    rng = np.random.default_rng(10)
    true_pos = np.array([0.0, 0.0])
    true_path = [true_pos]

    fig, ax = plt.subplots(figsize=(9, 9))
    show_estimate(ax, mean, cov, DrawXs=False, Color="C0",
                  DrawAxes=False, Legend=False)

    for delta in moves:
        Q = k_move * np.linalg.norm(delta) * np.eye(2)

        # The robot moves: the actual move differs from the intended one.
        true_pos = true_pos + delta + rng.multivariate_normal([0, 0], Q)
        true_path.append(true_pos)

        # Predict: the ellipse moves and grows.
        mean, cov = kalman_predict(mean, cov, delta, Q)
        show_estimate(ax, mean, cov, DrawXs=False, Color="C1",
                      DrawAxes=False, Legend=False)

        # The sensor reads the true position, plus noise.
        reading = true_pos + rng.multivariate_normal([0, 0], R)
        ax.plot(*reading, "o", color="gray", markersize=5)

        # Update: the ellipse moves toward the reading and shrinks.
        mean, cov = kalman_update(mean, cov, reading, R)
        show_estimate(ax, mean, cov, DrawXs=False, Color="C2",
                      DrawAxes=False, Legend=False)

    true_path = np.array(true_path)
    ax.plot(true_path[:, 0], true_path[:, 1], "k.-", linewidth=1,
            label="true path")

    # Legend entries for the ellipses (drawn without their own entries).
    ax.plot([], [], color="C0", linewidth=2, label="starting guess")
    ax.plot([], [], color="C1", linewidth=2, label="after move (predict)")
    ax.plot([], [], color="C2", linewidth=2, label="after sensor (update)")
    ax.plot([], [], "o", color="gray", markersize=5, label="sensor reading")

    finish_plot(fig, ax, "Kalman filter: move, sense, repeat",
                legend_loc="lower right")


def example4():
    """Predict only: move three times with no sensor readings. Each move
    adds Q, so the ellipse grows and, because Q here is round, it also
    becomes rounder."""
    mean = np.array([1.0, 1.0])
    cov = np.array([[0.30, 0.20],      # just after a good sensor fix:
                    [0.20, 0.20]])     #   small, long and tilted
    delta = np.array([2.5, 0.5])       # the same move each time
    Q = 0.4 * np.eye(2)                # move error, the same in every direction

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.set_ylim(-1.5, 4.0)             # leave room for the legend below
    show_estimate(ax, mean, cov, DrawXs=False, Color="C0", Name="start")
    for step, color in zip(range(1, 4), ["C1", "C2", "C3"]):
        mean, cov = kalman_predict(mean, cov, delta, Q)
        show_estimate(ax, mean, cov, DrawXs=False, Color=color,
                      Name=f"move {step}")
    finish_plot(fig, ax, "Kalman filter predict: cov + Q after each move",
                legend_loc="lower right")


# AprilTag settings for the FTC examples. These are made-up values for
# illustration: tag positions come from your season's field drawings, and
# the errors should be measured on your own robot.
FTC_TAGS = np.array([[-36.0, 72.0], [36.0, 72.0], [-72.0, -24.0]])
RANGE_FRAC = 0.06                       # range error: 6% of the range
SIGMA_BEARING = np.radians(2.0)         # bearing error: 2 degrees


def example5():
    """What one AprilTag reading tells us, from several spots on the field:
    a long thin ellipse along the line of sight, because the bearing is
    good and the range is not. The gray dots are 300 simulated readings
    from each spot; the ellipse is the covariance from apriltag_cov."""
    tag = FTC_TAGS[1]
    spots = np.array([[-48.0, -48.0], [30.0, -50.0], [60.0, 10.0],
                      [-30.0, 20.0], [20.0, 40.0]])
    rng = np.random.default_rng(2)

    fig, ax = plt.subplots(figsize=(8, 8))
    draw_field(ax, [tag])
    for k, spot in enumerate(spots):
        ax.plot([spot[0], tag[0]], [spot[1], tag[1]], ":", color="gray",
                linewidth=1)
        readings = np.array([apriltag_reading(spot, tag, RANGE_FRAC,
                                              SIGMA_BEARING, rng)[0]
                             for _ in range(300)])
        ax.scatter(readings[:, 0], readings[:, 1], s=3, color="gray",
                   alpha=0.5, label="simulated readings" if k == 0 else None)
        diff = tag - spot
        R = apriltag_cov(np.hypot(*diff), np.arctan2(diff[1], diff[0]),
                         RANGE_FRAC * np.hypot(*diff), SIGMA_BEARING)
        show_estimate(ax, spot, R, DrawXs=False, Color="C0",
                      DrawAxes=False, Legend=False)
    ax.plot([], [], color="C0", linewidth=2, label="1-sigma ellipse of R")
    finish_plot(fig, ax, "AprilTag readings: good bearing, poor range",
                legend_loc="upper left", units="(inches)")


def example6(seed=8):
    """An FTC robot drives around the field. Odometry gives each small move
    (predict); every few moves the camera sees an AprilTag (update).
    Partway along, another robot bumps ours sideways; odometry never
    notices. For comparison, the dashed line uses odometry alone."""
    # Corners of the route; the robot drives between them in 6-inch steps.
    corners = np.array([[-48.0, -48.0], [48.0, -48.0], [48.0, 30.0],
                        [-20.0, 30.0], [-48.0, 0.0], [-48.0, -40.0]])
    steps = []
    for a, b in zip(corners[:-1], corners[1:]):
        n = int(np.ceil(np.hypot(*(b - a)) / 6.0))
        steps += [(b - a) / n] * n
    steps = np.array(steps)

    # The filter's model of odometry error: variance k_move per inch moved.
    k_move = 0.15
    # How the simulated robot's odometry actually goes wrong: real odometry
    # errors are partly systematic, which is what makes them add up. Here
    # the wheels read 3% short, the heading drifts 0.15 degrees per move,
    # and there is a little random error on top.
    scale_err = 1.03
    heading_drift = np.radians(0.15)
    k_random = 0.03
    bump_step, bump = 8, np.array([0.0, 10.0])     # shoved 10 inches
    read_every = 5                    # an AprilTag reading every 5 moves
    max_range = 100.0                 # tags farther than this are not seen

    rng = np.random.default_rng(seed)
    true_pos = corners[0].copy()
    mean = corners[0].copy()          # the robot starts at a known spot,
    cov = 1.0 * np.eye(2)             #   to within about an inch
    odo_only = corners[0].copy()
    heading_err = 0.0

    true_path, odo_path, est_path = [true_pos], [odo_only], [mean]
    fig, ax = plt.subplots(figsize=(8, 8))
    draw_field(ax, FTC_TAGS)

    for i, delta in enumerate(steps, start=1):
        # The robot actually moves a little differently from what
        # odometry reports.
        heading_err += heading_drift
        c, s = np.cos(heading_err), np.sin(heading_err)
        actual = scale_err * np.array([[c, -s], [s, c]]) @ delta
        true_pos = true_pos + actual + rng.multivariate_normal(
            [0, 0], k_random * np.linalg.norm(delta) * np.eye(2))
        if i == bump_step:
            true_pos = true_pos + bump
            ax.annotate("bumped", true_pos, xytext=(10, -15),
                        textcoords="offset points", fontsize=9,
                        arrowprops=dict(arrowstyle="->", color="C3"))

        Q = k_move * np.linalg.norm(delta) * np.eye(2)
        mean, cov = kalman_predict(mean, cov, delta, Q)
        odo_only = odo_only + delta

        if i % read_every == 0:
            dists = np.hypot(*(FTC_TAGS - true_pos).T)
            if dists.min() <= max_range:
                tag = FTC_TAGS[np.argmin(dists)]
                z, R = apriltag_reading(true_pos, tag, RANGE_FRAC,
                                        SIGMA_BEARING, rng)
                show_estimate(ax, mean, cov, DrawXs=False, Color="C1",
                              DrawAxes=False, Legend=False)
                ax.plot([z[0], tag[0]], [z[1], tag[1]], ":", color="gray",
                        linewidth=0.8)
                ax.plot(*z, "o", color="gray", markersize=4)
                mean, cov = kalman_update(mean, cov, z, R)
                show_estimate(ax, mean, cov, DrawXs=False, Color="C2",
                              DrawAxes=False, Legend=False)

        true_path.append(true_pos)
        odo_path.append(odo_only)
        est_path.append(mean)

    true_path, odo_path, est_path = map(np.array, (true_path, odo_path,
                                                   est_path))
    ax.plot(true_path[:, 0], true_path[:, 1], "k-", linewidth=1,
            label="true path")
    ax.plot(odo_path[:, 0], odo_path[:, 1], "--", color="C3", linewidth=1,
            label="odometry only")
    ax.plot(est_path[:, 0], est_path[:, 1], "-", color="C0", linewidth=1,
            label="Kalman estimate")
    ax.plot([], [], color="C1", linewidth=2, label="before AprilTag (predict)")
    ax.plot([], [], color="C2", linewidth=2, label="after AprilTag (update)")
    ax.plot([], [], "o", color="gray", markersize=4,
            label="AprilTag reading")
    finish_plot(fig, ax, "FTC robot: odometry + AprilTags",
                legend_loc="center", units="(inches)")

    err_k = np.hypot(*(est_path - true_path).T)
    err_o = np.hypot(*(odo_path - true_path).T)
    print(f"seed {seed}: mean error: Kalman {err_k.mean():.1f} in, odometry "
          f"only {err_o.mean():.1f} in")
    print(f"final error: Kalman {err_k[-1]:.1f} in, odometry only "
          f"{err_o[-1]:.1f} in; worst: Kalman {err_k.max():.1f} in, "
          f"odometry only {err_o.max():.1f} in")


def bell(x, mu, var):
    """The 1D bell curve (normal density) with mean mu and variance var."""
    return np.exp(-(x - mu)**2 / (2 * var)) / np.sqrt(2 * np.pi * var)


def example7():
    """Bayes in 1D: multiply two bell curves, then normalize.

    Odometry says 30 +/- 4 in, the camera says 34 +/- 2 in. Their product
    is already the right shape, a bell curve centered at 33.2 with sigma
    1.8, but its area is only about 0.06. Dividing by that area
    (normalizing) gives the updated estimate."""
    mu1, var1 = 30.0, 16.0          # odometry
    mu2, var2 = 34.0, 4.0           # camera
    x = np.linspace(15, 45, 1000)
    p1 = bell(x, mu1, var1)
    p2 = bell(x, mu2, var2)
    product = p1 * p2
    area = np.trapezoid(product, x)     # = bell(mu2, mu1, var1 + var2)
    posterior = product / area

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, p1, color="C0", label="odometry: 30 $\\pm$ 4")
    ax.plot(x, p2, color="C1", label="camera: 34 $\\pm$ 2")
    ax.plot(x, product, "k--", label=f"product (area {area:.3f})")
    ax.plot(x, posterior, color="C2", linewidth=2,
            label="product / area: 33.2 $\\pm$ 1.8")
    ax.set_title("Bayes: multiply, then normalize")
    ax.set_xlabel("x (in)")
    ax.set_ylabel("probability density")
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    wait_for_key(fig)


if __name__ == "__main__":
    example1()
    example2()
    example3()
    example4()
    example5()
    example6()
    example7()
