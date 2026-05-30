# Double Pendulum Chaos Visualization
#
# Demonstrates sensitivity to initial conditions (chaos) by simulating
# many double pendulums in parallel with slightly perturbed starting angles.
# All pendulums start nearly identically but rapidly diverge -- the hallmark
# of a chaotic system. Uses symplectic Euler integration to preserve energy
# structure over long runs.
#
# Controls:
#   R     - reset simulation
#   SPACE - pause/resume
#   Click - perturb all pendulums toward cursor
#
# References:
#   - https://en.wikipedia.org/wiki/Double_pendulum
#   - Strogatz, "Nonlinear Dynamics and Chaos", Ch. 6

import math

import taichi as ti

ti.init(arch=ti.gpu)

# --- Simulation parameters ---
N = 256  # number of parallel pendulums (showcases GPU parallelism)
L1 = 0.15  # length of first arm (in screen coords)
L2 = 0.15  # length of second arm
M1 = 1.0  # mass of first bob
M2 = 1.0  # mass of second bob
G = 9.81  # gravitational acceleration
dt = 0.0005  # timestep
substeps = 20  # substeps per frame

# Perturbation spread: initial angle offset range across the ensemble.
# Smaller values make divergence take longer to appear (more dramatic).
perturbation = 0.001

# --- State: generalized coordinates (theta1, theta2) and momenta (p1, p2) ---
theta1 = ti.field(ti.f64, N)
theta2 = ti.field(ti.f64, N)
omega1 = ti.field(ti.f64, N)  # angular velocity of arm 1
omega2 = ti.field(ti.f64, N)  # angular velocity of arm 2

# Rendering buffers
pivot = ti.Vector.field(2, ti.f32, ())
bob1 = ti.Vector.field(2, ti.f32, N)
bob2 = ti.Vector.field(2, ti.f32, N)

# Trail history for the tip of each pendulum (ring buffer)
trail_len = 256
trail = ti.Vector.field(2, ti.f32, (N, trail_len))
trail_idx = ti.field(ti.i32, ())

# Paused flag
paused = ti.field(ti.i32, ())


@ti.kernel
def initialize():
    """Set up N pendulums with slightly different initial angles."""
    paused[None] = 0
    trail_idx[None] = 0
    pivot[None] = ti.Vector([0.5, 0.7])

    # Base initial condition: both arms pointing down-right
    base_theta1 = math.pi * 0.75
    base_theta2 = math.pi * 0.75

    for i in range(N):
        # Uniformly spread perturbations across the ensemble
        frac = (ti.cast(i, ti.f64) / N - 0.5) * 2.0  # in [-1, 1]
        theta1[i] = base_theta1 + frac * perturbation
        theta2[i] = base_theta2 + frac * perturbation * 0.5
        omega1[i] = 0.0
        omega2[i] = 0.0

    # Clear trails
    for i, j in ti.ndrange(N, trail_len):
        trail[i, j] = pivot[None]


@ti.kernel
def step():
    """Advance all pendulums by one timestep using the exact equations of motion.

    The double pendulum equations (Lagrangian mechanics):
      d(omega1)/dt = [-g(2*m1+m2)*sin(t1) - m2*g*sin(t1-2*t2)
                      - 2*sin(t1-t2)*m2*(omega2^2*L2 + omega1^2*L1*cos(t1-t2))]
                     / [L1*(2*m1+m2-m2*cos(2*t1-2*t2))]

      d(omega2)/dt = [2*sin(t1-t2)*(omega1^2*L1*(m1+m2) + g*(m1+m2)*cos(t1)
                      + omega2^2*L2*m2*cos(t1-t2))]
                     / [L2*(2*m1+m2-m2*cos(2*t1-2*t2))]
    """
    for i in range(N):
        t1 = theta1[i]
        t2 = theta2[i]
        w1 = omega1[i]
        w2 = omega2[i]

        delta = t1 - t2

        # Denominators
        denom1 = L1 * (2.0 * M1 + M2 - M2 * ti.cos(2.0 * t1 - 2.0 * t2))
        denom2 = L2 * (2.0 * M1 + M2 - M2 * ti.cos(2.0 * t1 - 2.0 * t2))

        # Angular accelerations
        alpha1 = (
            -G * (2.0 * M1 + M2) * ti.sin(t1)
            - M2 * G * ti.sin(t1 - 2.0 * t2)
            - 2.0 * ti.sin(delta) * M2 * (w2 * w2 * L2 + w1 * w1 * L1 * ti.cos(delta))
        ) / denom1

        alpha2 = (
            2.0
            * ti.sin(delta)
            * (
                w1 * w1 * L1 * (M1 + M2)
                + G * (M1 + M2) * ti.cos(t1)
                + w2 * w2 * L2 * M2 * ti.cos(delta)
            )
        ) / denom2

        # Symplectic Euler: update velocities first, then positions
        omega1[i] = w1 + alpha1 * dt
        omega2[i] = w2 + alpha2 * dt
        theta1[i] = t1 + omega1[i] * dt
        theta2[i] = t2 + omega2[i] * dt


@ti.kernel
def compute_positions():
    """Convert generalized coordinates to Cartesian positions for rendering."""
    piv = pivot[None]
    for i in range(N):
        t1 = ti.cast(theta1[i], ti.f32)
        t2 = ti.cast(theta2[i], ti.f32)
        x1 = piv[0] + L1 * ti.sin(t1)
        y1 = piv[1] - L1 * ti.cos(t1)
        bob1[i] = ti.Vector([x1, y1])

        x2 = x1 + L2 * ti.sin(t2)
        y2 = y1 - L2 * ti.cos(t2)
        bob2[i] = ti.Vector([x2, y2])

    # Record trail for each pendulum
    idx = trail_idx[None]
    for i in range(N):
        trail[i, idx % trail_len] = bob2[i]


@ti.kernel
def advance_trail():
    trail_idx[None] = trail_idx[None] + 1


def main():
    res = 800
    gui = ti.GUI("Double Pendulum Chaos", (res, res), background_color=0x1A1A2E)

    initialize()

    print("[Double Pendulum Chaos]")
    print(f"  Simulating {N} pendulums in parallel with perturbation = {perturbation}")
    print("  Controls: R=reset, SPACE=pause, Click=perturb")

    while gui.running:
        for e in gui.get_events(ti.GUI.PRESS):
            if e.key in [ti.GUI.ESCAPE, ti.GUI.EXIT]:
                gui.running = False
            elif e.key == "r":
                initialize()
            elif e.key == ti.GUI.SPACE:
                paused[None] = not paused[None]

        if not paused[None]:
            for _ in range(substeps):
                step()
            compute_positions()
            advance_trail()

        # Draw trails (fading older segments)
        idx = trail_idx[None]
        trail_np = trail.to_numpy()
        for t in range(1, min(idx, trail_len)):
            age = (idx - t) / trail_len
            alpha = max(0, 1.0 - age)
            # Only draw a subset of pendulum trails to avoid clutter
            step_skip = max(1, N // 32)
            for i in range(0, N, step_skip):
                curr = (idx - t) % trail_len
                prev = (idx - t - 1) % trail_len
                p1 = trail_np[i, prev]
                p2 = trail_np[i, curr]
                # Color by pendulum index for visual distinction
                hue = i / N
                r = int(255 * (0.5 + 0.5 * math.sin(2 * math.pi * hue)))
                g = int(255 * (0.5 + 0.5 * math.sin(2 * math.pi * hue + 2.094)))
                b = int(255 * (0.5 + 0.5 * math.sin(2 * math.pi * hue + 4.189)))
                r = int(r * alpha)
                g = int(g * alpha)
                b = int(b * alpha)
                color = (r << 16) | (g << 8) | b
                gui.line(p1, p2, radius=1, color=color)

        # Draw pendulum arms and bobs
        piv_np = pivot.to_numpy()
        bob1_np = bob1.to_numpy()
        bob2_np = bob2.to_numpy()

        # Draw a subset of pendulums (all N would be too dense)
        draw_every = max(1, N // 16)
        for i in range(0, N, draw_every):
            # Arm color: white with slight alpha variation
            gui.line(piv_np, bob1_np[i], radius=1, color=0x4A4A6A)
            gui.line(bob1_np[i], bob2_np[i], radius=1, color=0x4A4A6A)

        # Draw bobs for all pendulums (small circles)
        gui.circles(bob2_np, radius=2, color=0xE94560)
        gui.circles(bob1_np, radius=3, color=0x0F3460)

        # Draw pivot
        gui.circle(piv_np, radius=5, color=0xFFFFFF)

        # HUD
        gui.text(f"N={N} pendulums | perturbation={perturbation}", pos=(0.02, 0.97), color=0xAAAAAA)
        if paused[None]:
            gui.text("PAUSED", pos=(0.45, 0.5), color=0xFFFFFF)

        gui.show()


if __name__ == "__main__":
    main()
