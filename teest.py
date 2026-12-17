import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, Slider

# ===== SI BASE SCALING & PHYSICAL CONSTANTS =====
L_scale = 1e-3                      # 1 sim length unit = 10^-3 m (1 mm)
G = 6.67430e-11                     # SI Gravitational Constant (m^3 kg^-1 s^-2)
m = (4.0 * (L_scale**3)) / G        # ~59.931 kg (preserves exact dimensionless dynamics at dt = 1 ms)

n = 300
particle_radius = 0.5 * L_scale     # 5.0e-4 m (diameter = 1.0e-3 m = 1 mm)
contact_dist = 2.0 * particle_radius  # Touching distance = 1.0e-3 m
inirad = 18.0 * L_scale             # 1.8e-2 m (18 mm initial cluster radius)
softcore = 0.35 * L_scale           # 3.5e-4 m
K_contact = 1200.0 * m              # ~7.19e4 N/m (kg s^-2)
dt = 0.001                          # 1.0e-3 s (1 ms)

# ===== SI FRICTION (DAMPING) & PULSED PERTURBATION PARAMETERS =====
Kdamp = 0.95 * m                    # ~56.93 kg/s (N s / m)
A = 1.5                             # Tidal gradient acceleration (s^-2)
Omega = 5.0                         # Angular frequency (rad/s)

pert_start_step = 22000             # First pulse at t = 22.0 s
pert_end_step = 45000               # Pulses end at t = 45.0 s
pert_interval = 8000                # Repeats every 8.0 s (22s, 30s, 38s)
pert_duration = 500                 # Pulse duration = 0.5 s

# ===== SIMULATION RECORDING SETTINGS =====
total_steps = 65000                 # 65.0 s total duration
record_every = 50                   # 1,300 recorded frames (every 0.05 s)
num_frames = total_steps // record_every
neighbor_cutoff = 1.35 * L_scale    # 1.35e-3 m (first coordination shell)

i_idx, j_idx = np.tril_indices(n, k=-1)


def is_perturbation_active(step):
    """Returns True for 500 steps every 8,000 steps between 22,000 and 45,000."""
    if step < pert_start_step or step >= pert_end_step:
        return False
    return ((step - pert_start_step) % pert_interval) < pert_duration


def compute_physics(pos, v, t_pulse, pert_active):
    diff = pos[i_idx] - pos[j_idx]
    dist_sq = diff[:, 0]**2 + diff[:, 1]**2
    d_raw = np.sqrt(dist_sq) + 1e-15  # m

    # 1. Softened SI Gravity (N) & Gravitational Potential Energy (J)
    d_grav = np.sqrt(dist_sq + softcore**2)
    Fgrav = (G * m * m) / (d_grav**2)
    U_grav = -np.sum((G * m * m) / d_grav)

    # 2. Hard-Shell Contact Repulsion (N, activates when d_raw < 1.0e-3 m)
    overlap = np.maximum(0.0, contact_dist - d_raw)
    Frep = K_contact * overlap

    Fnet = Frep - Fgrav
    Fvec = (diff / d_raw[:, None]) * Fnet[:, None]
    Ftot = np.zeros((n, 2))
    np.add.at(Ftot, i_idx, Fvec)
    np.add.at(Ftot, j_idx, -Fvec)

    # 3. Center-of-Mass Viscous Friction (N) & Dissipated Power (W = J/s)
    v_cm = np.mean(v, axis=0)
    v_rel = v - v_cm
    Ftot += -Kdamp * v_rel
    power_damped = Kdamp * np.sum(v_rel**2)

    # 4. Pulsed Quadrupolar Perturbation (N = kg * m/s^2)
    if pert_active:
        pos_rel = pos - np.mean(pos, axis=0)
        wave = A * np.sin(Omega * t_pulse)
        Ftot[:, 0] += m * wave * pos_rel[:, 0]
        Ftot[:, 1] -= m * wave * pos_rel[:, 1]

    anet = Ftot / m  # m/s^2
    return anet, U_grav, power_damped, d_raw


# ===== STEP 1: PRECOMPUTE & RECORD ALL 65,000 STEPS IN SI UNITS =====
np.random.seed(67)
r = inirad * np.sqrt(np.random.rand(n))
theta = np.random.uniform(0, 2 * np.pi, n)
pos = np.column_stack((r * np.cos(theta), r * np.sin(theta)))  # m
v = np.zeros((n, 2))                                          # m/s

hist_pos = np.zeros((num_frames, n, 2))
hist_time = np.zeros(num_frames)
hist_nn_dist = np.zeros(num_frames)
hist_u_grav = np.zeros(num_frames)
hist_e_damped = np.zeros(num_frames)
hist_pert_on = np.zeros(num_frames, dtype=bool)

t = 0.0
cum_damped = 0.0
t_pulse = 0.0
anet, u_grav, p_damp, d_raw = compute_physics(pos, v, t_pulse, False)

print(f"Calculating {total_steps} SI steps (Diameter = {contact_dist:.1e} m, m = {m:.2f} kg)...")
for step in range(total_steps):
    pert_now = is_perturbation_active(step)
    t_pulse = (((step - pert_start_step) % pert_interval) * dt) if pert_now else 0.0

    if step % record_every == 0:
        idx = step // record_every
        hist_pos[idx] = pos
        hist_time[idx] = t
        hist_u_grav[idx] = u_grav
        hist_e_damped[idx] = cum_damped
        hist_pert_on[idx] = pert_now

        neighbors = d_raw[d_raw < neighbor_cutoff]
        hist_nn_dist[idx] = np.mean(neighbors) if len(neighbors) > 0 else np.nan

    if step % 5000 == 0:
        print(f"  Step {step} / {total_steps} (t = {t:.1f} s) calculated...")

    v += anet * 0.5 * dt
    pos += v * dt
    t += dt

    next_pert = is_perturbation_active(step + 1)
    next_t_pulse = (((step + 1 - pert_start_step) % pert_interval) * dt) if next_pert else 0.0
    anet, u_grav, p_damp, d_raw = compute_physics(pos, v, next_t_pulse, next_pert)
    v += anet * 0.5 * dt

    cum_damped += p_damp * dt  # J (W * s)

print("Calculation complete! Opening SI 4-panel playback window...")

# ===== SINGLE 2x2 WINDOW LAYOUT (SI UNITS) =====
fig, axs = plt.subplots(2, 2, figsize=(13.5, 9.5))
plt.subplots_adjust(left=0.08, right=0.97, top=0.93, bottom=0.14, wspace=0.25, hspace=0.32)

ax_sim = axs[0, 0]   # Top-Left: Chaand Simulation (m)
ax_nn  = axs[0, 1]   # Top-Right: Neighbor Interparticle Distance (m) vs Time (s)
ax_ug  = axs[1, 0]   # Bottom-Left: Gravitational Potential Energy (J) vs Time (s)
ax_ed  = axs[1, 1]   # Bottom-Right: Cumulative Damping Energy Loss (J) vs Time (s)

# 1. Simulation Panel Setup (True SI meters, locked to data coordinates on zoom)
view_limit = 30.0 * L_scale  # 0.03 m
ax_sim.set_xlim(-view_limit, view_limit)
ax_sim.set_ylim(-view_limit, view_limit)
ax_sim.set_aspect('equal', adjustable='box')
ax_sim.grid(True, alpha=0.3)
ax_sim.set_xlabel("x (m)")
ax_sim.set_ylabel("y (m)")
ax_sim.ticklabel_format(style='sci', axis='both', scilimits=(-3, -3))
ax_sim.set_title(f"Chaand (r = {particle_radius:.1e} m | Perturbation: OFF)", fontweight="bold")

patches = [
    plt.Circle(
        (hist_pos[0, i, 0], hist_pos[0, i, 1]),
        radius=particle_radius,
        facecolor='dodgerblue',
        edgecolor='navy',
        linewidth=0.65,
        alpha=0.85,
    )
    for i in range(n)
]
for p in patches:
    ax_sim.add_patch(p)


def shade_perturbation_pulses(ax):
    """Shades each 0.5 s perturbation window between 22.0 s and 45.0 s."""
    for s in range(pert_start_step, pert_end_step, pert_interval):
        t0 = s * dt
        t1 = min(s + pert_duration, pert_end_step) * dt
        label = "Perturbation Pulse (0.5 s)" if s == pert_start_step else None
        ax.axvspan(t0, t1, color="crimson", alpha=0.18, label=label)


# 2. Mean Neighbor Distance vs Time (m vs s)
shade_perturbation_pulses(ax_nn)
ax_nn.plot(hist_time, hist_nn_dist, color="teal", lw=1.6, label=f"Mean Neighbor Dist (< {neighbor_cutoff:.2e} m)")
ax_nn.axhline(contact_dist, color="crimson", linestyle="--", lw=1.2, label=f"Hexagonal Contact ({contact_dist:.1e} m)")
cursor_nn = ax_nn.axvline(0, color="black", linestyle=":", lw=1.3)
ax_nn.set_title("Mean Neighbor Interparticle Distance vs Time", fontweight="bold")
ax_nn.set_xlabel("Time (s)")
ax_nn.set_ylabel("Distance (m)")
ax_nn.ticklabel_format(style='sci', axis='y', scilimits=(-3, -3))
ax_nn.grid(True, alpha=0.3)
ax_nn.legend(loc="upper right", fontsize=8)

# 3. Total Gravitational Potential Energy vs Time (J vs s)
shade_perturbation_pulses(ax_ug)
ax_ug.plot(hist_time, hist_u_grav, color="royalblue", lw=1.6, label="Gravitational Potential Energy (J)")
cursor_ug = ax_ug.axvline(0, color="black", linestyle=":", lw=1.3)
ax_ug.set_title("Total Gravitational Potential Energy vs Time", fontweight="bold")
ax_ug.set_xlabel("Time (s)")
ax_ug.set_ylabel("Potential Energy (J)")
ax_ug.ticklabel_format(style='sci', axis='y', scilimits=(-3, 3))
ax_ug.grid(True, alpha=0.3)
ax_ug.legend(loc="upper right", fontsize=8)

# 4. Cumulative Energy Lost via Damping vs Time (J vs s)
shade_perturbation_pulses(ax_ed)
ax_ed.plot(hist_time, hist_e_damped, color="darkorange", lw=1.6, label="Cumulative Damped Energy (J)")
cursor_ed = ax_ed.axvline(0, color="black", linestyle=":", lw=1.3)
ax_ed.set_title("Cumulative Energy Lost via Damping vs Time", fontweight="bold")
ax_ed.set_xlabel("Time (s)")
ax_ed.set_ylabel("Dissipated Energy (J)")
ax_ed.ticklabel_format(style='sci', axis='y', scilimits=(-3, 3))
ax_ed.grid(True, alpha=0.3)
ax_ed.legend(loc="lower right", fontsize=8)

# ===== PLAYBACK CONTROLS (SLIDER + PAUSE/PLAY BUTTON) =====
is_playing = True
current_frame = 0
updating_slider = False

ax_slider = plt.axes([0.14, 0.06, 0.72, 0.025])
frame_slider = Slider(ax_slider, "Step ", 0, num_frames - 1, valinit=0, valstep=1)
frame_slider.valtext.set_text(f"0 / {total_steps} (0.00 s)")

ax_play = plt.axes([0.41, 0.015, 0.18, 0.036])
btn_play = Button(ax_play, "Pause", color="#e0e0e0", hovercolor="#cccccc")
btn_play.label.set_fontweight("bold")


def render_frame(idx):
    global current_frame
    current_frame = int(idx)
    t_val = hist_time[current_frame]
    active = hist_pert_on[current_frame]
    face_col = 'crimson' if active else 'dodgerblue'

    for i, p in enumerate(patches):
        p.center = (hist_pos[current_frame, i, 0], hist_pos[current_frame, i, 1])
        p.set_facecolor(face_col)

    cursor_nn.set_xdata([t_val, t_val])
    cursor_ug.set_xdata([t_val, t_val])
    cursor_ed.set_xdata([t_val, t_val])

    ax_sim.set_title(
        f"Chaand (r = {particle_radius:.1e} m | Perturbation: {'ON' if active else 'OFF'})",
        fontweight="bold",
    )
    frame_slider.valtext.set_text(f"{current_frame * record_every} / {total_steps} ({t_val:.2f} s)")


def on_slider_change(val):
    if not updating_slider:
        render_frame(int(val))
        fig.canvas.draw_idle()


def toggle_play(event):
    global is_playing
    is_playing = not is_playing
    btn_play.label.set_text("Pause" if is_playing else "Play")
    fig.canvas.draw_idle()


frame_slider.on_changed(on_slider_change)
btn_play.on_clicked(toggle_play)


def animate(frame):
    global updating_slider
    if is_playing:
        next_idx = (current_frame + 1) % num_frames
        updating_slider = True
        frame_slider.set_val(next_idx)
        updating_slider = False
        render_frame(next_idx)
    return patches + [cursor_nn, cursor_ug, cursor_ed]


ani = FuncAnimation(fig, animate, interval=20, blit=False, cache_frame_data=False)
plt.show()