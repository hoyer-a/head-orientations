# %%
import os
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pyfar as pf
import spharpy
import scipy as sc

from head_orientations.head_orientation_class import HeadOrientationsDataset
from head_orientations.metrics import HeadOrientationsMetrics
from head_orientations.plot import *


# %%

PROJECT_ROOT = Path(
    os.environ.get(
        "HATO_PROJECT_ROOT",
        Path(__file__).resolve().parents[4],
    )
)
RESULTS_DIR = PROJECT_ROOT / "_results"
RESULTS_2M_DIR = RESULTS_DIR / "2m radius"

SOFA_DIR = str(RESULTS_2M_DIR / "sofa" / "raw_data")
COL_NATURAL_HEAD = str(RESULTS_2M_DIR / "coloration" / "natural_head")
COL_NATURAL_FIXED = str(RESULTS_2M_DIR / "coloration" / "natural_fixed")
LOC_MATRIX_DIR_TEMPLATE = str(
    RESULTS_2M_DIR
    / "localization_metrics_barumerli"
    / "{case}"
    / "prediction_matrices"
)

OUTPUT_DIR = str(Path(__file__).resolve().parent)

Dataset = HeadOrientationsDataset.from_directory(SOFA_DIR)

# ------ Fig 1: PLOT HRTFS IN PLANE: 1x2 SUBPLOTS WITH SHARED COLORBAR --------
ho_fixed = Dataset.get_head_orientations(0, 0, 0)

fig, axs = plt.subplots(1, 2, figsize=(9, 4), dpi=300)

_, ax_median, qm_median, _ = plot_single_spectral_difference(
    ho_fixed,
    None,
    'median',
    ear='left',
    limits=(-25, 25),
    ax=axs[0],
    colorbar=False,
    show=False,
)
ax_median.set_ylabel("Elevation in degree")
ax_median.set_title("a) Median plane")

_, ax_horizontal, qm_horizontal, _ = plot_single_spectral_difference(
    ho_fixed,
    None,
    'horizontal',
    ear='left',
    limits=(-25, 25),
    ax=axs[1],
    colorbar=False,
    show=False,
)
ax_horizontal.set_ylabel("Azimuth in degree")
ax_horizontal.set_title("b) Horizontal plane")

for axis in (ax_median, ax_horizontal):
    for label in axis.get_xticklabels():
        if label.get_text().strip() == "600":
            label.set_visible(False)

fig.subplots_adjust(bottom=0.24, wspace=0.25)
cbar_ax = fig.add_axes([0.24, 0.07, 0.52, 0.03])
cbar = fig.colorbar(
    qm_horizontal if qm_horizontal is not None else qm_median,
    cax=cbar_ax,
    orientation='horizontal',
)
cbar.set_label('Magnitude in dB')

plt.savefig(os.path.join(OUTPUT_DIR, 'fixed_hrtf_subplots.png'))

# %%
# ----------------------------- Fig 3: PLOT HRTFs -----------------------------
RAW_DATA_DIR = RESULTS_2M_DIR / "sofa" / "raw_data"
fp_neutral = str(RAW_DATA_DIR / "bend0.0_elev0.0_azim0.0" / "HRIR_lebedev44_and_planes.sofa")
fp_head = str(RAW_DATA_DIR / "bend0.5_elev0.5_azim0.5" / "HRIR_lebedev44_and_planes.sofa")
fp_bend = str(RAW_DATA_DIR / "bend-40.0_elev0.0_azim0.0" / "HRIR_lebedev44_and_planes.sofa")
fp_flex = str(RAW_DATA_DIR / "bend0.0_elev55.0_azim0.0" / "HRIR_lebedev44_and_planes.sofa")
fp_ext = str(RAW_DATA_DIR / "bend0.0_elev-55.0_azim0.0" / "HRIR_lebedev44_and_planes.sofa")
fp_rot = str(RAW_DATA_DIR / "bend0.0_elev0.0_azim60.0" / "HRIR_lebedev44_and_planes.sofa")

neutral, source, _ = pf.io.read_sofa(fp_neutral)
head, source, _ = pf.io.read_sofa(fp_head)
bend, source, _ = pf.io.read_sofa(fp_bend)
flex, source, _ = pf.io.read_sofa(fp_flex)
ext, source, _ = pf.io.read_sofa(fp_ext)
rot, source, _ = pf.io.read_sofa(fp_rot)
# %%
# ---------------------------- SOURCE POSITIONS -------------------------------
Ear = 0
low_elev_idx = source.find_nearest(
    pf.Coordinates.from_spherical_elevation(0, -145/180*np.pi, 1))[0]
low_front_elev_idx = source.find_nearest(
    pf.Coordinates.from_spherical_elevation(0, -90/180*np.pi, 1))[0]

# ---------------------------- PLOTS ------------------------------------------
source_case = ['-145', '-90']
indices = \
    [low_elev_idx, low_front_elev_idx]

for (case, id) in zip(source_case, indices):
    fig = plt.figure(dpi=300)
    ax = pf.plot.time_freq(ext[id][Ear], label='natural')
    pf.plot.time_freq(neutral[id][Ear], ax=ax, label='fixed')
    # pf.plot.time_freq(bend[id][Ear], ax=ax, label='bend')
    # pf.plot.time_freq(flex[id][Ear], ax=ax, label='flex')
    pf.plot.time_freq(head[id][Ear], ax=ax, label='head')

    # pf.plot.time_freq(rot[id][Ear], ax=ax, label='rot')
    ax[1].set_ylim((-40, 20))
    ax[0].set_title(f'Extension (bend: 0; elev: -55; azim; 0)\nsource {case} (azimuth: {source[id].azimuth/np.pi*180}; '
              f'elevation: {source[id].elevation/np.pi*180})')

    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR,
                             f'hrtf_ext_vs_fixed_vs_head_{case}.png'))

# %%
# ------------ Fig. 4: EXTREME SPECTRAL DIFFERENCE IN MEDIAN PLANE ------------
ho_head = Dataset.get_head_orientations(0.5, 0.5, 0.5)
ho_bend = Dataset.get_head_orientations(-40, 0, 0)
ho_rotation = Dataset.get_head_orientations(0, 0, 60)
ho_flexion = Dataset.get_head_orientations(0, 55, 0)
ho_extension = Dataset.get_head_orientations(0, -55, 0)

plane = "median"
ear = "left"
db_threshold = 1.0
limits = (-20.0, 20.0)
row_order = [
    ("neutral", ho_fixed),
    ("bend", ho_bend),
    ("rotate", ho_rotation),
    ("flexion", ho_flexion),
    ("extension", ho_extension),
]
references = [("head", ho_head), ("fixed", ho_fixed)]
shared_mappable = None

fig, axes = plt.subplots(
    5,
    2,
    figsize=(7.4, 11.3),
    sharex=True,
    sharey=True,
    constrained_layout=True,
    dpi=300,
)
fig.suptitle(
    f"Spectral difference in dB ({plane} plane, {ear} ear)",
    fontsize=10.5,
)

for row, (movement, ho_movement) in enumerate(row_order):
    for col, (reference_name, reference) in enumerate(references):
        ax = axes[row, col]
        _, ax, qm, _ = plot_single_spectral_difference(
            reference,
            ho_movement,
            plane=plane,
            ear=ear,
            db_threshold=db_threshold,
            limits=limits,
            ax=ax,
            colorbar=False,
            show=False,
        )
        if shared_mappable is None:
            shared_mappable = qm
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_title("")
        ax.set_yticks([0, 100, 200, 300])
        ax.tick_params(axis="y", labelleft=True, labelsize=11)
        ax.tick_params(
            axis="x",
            labelbottom=(row == len(row_order) - 1),
            labelsize=11,
        )
        if row == 0:
            ax.set_title(
                rf"$\mathbf{{{chr(97 + col)})}}$ {reference_name}",
                fontsize=12,
            )
        if col == 0:
            row_titles = {
                "neutral": "Neutral head orientation\n (fixed)",
                "bend": "Lateral bend\n$R_x = -40^\\circ$",
                "rotate": "Rotation\n$R_z = +60^\\circ$",
                "flexion": "Flexion\n$R_y = +55^\\circ$",
                "extension": "Extension\n$R_y = -55^\\circ$",
            }
            ax.text(
                -0.30,
                0.5,
                row_titles[movement],
                transform=ax.transAxes,
                rotation=90,
                va="center",
                ha="center",
                fontsize=12,
            )

fig.canvas.draw()
for bottom_ax in axes[-1, :]:
    for label in bottom_ax.get_xticklabels():
        if label.get_text().strip() == "600":
            label.set_visible(False)

fig.supxlabel("Frequency in Hz", y=0.07, x=0.56)
fig.supylabel("Polar angle in degree", x=0.065)
colorbar = fig.colorbar(
    shared_mappable,
    ax=axes,
    orientation="horizontal",
    fraction=0.04,
    pad=0.05,
    shrink=0.65,
    aspect=30,
)
colorbar.set_label("Magnitude in dB", fontsize=12)
fig.savefig(
    os.path.join(OUTPUT_DIR, "plots_sd_freq_extreme_median.png"),
    dpi=300,
    bbox_inches="tight",
    pad_inches=0.03,
)
plt.show()

# %%
# --------------- Fig 5: COLORATION: PLOT COLORATION OVER SOURCE --------------
source = ho_head.source_positions

fixed = HeadOrientationsMetrics(COL_NATURAL_HEAD, metric_keys=("pbc",),
                                comment='fixed')

ho = fixed.head_orientations
pbc = fixed.pbc

target = np.array([0, 55, 0])

mask = np.all(ho == target, axis=1)   # True where row matches target
idx = np.where(mask)[0]

fig = plt.figure(dpi=300)
ax, cf, cb = spharpy.plot.pcolor_map(source, pbc[*idx], colorbar=False,
                                     limits=(0, 100))
#plt.title(f"pbc\nbend: {target[0]}; elev: {target[1]}, azimuth: {target[2]}")
cb = plt.colorbar(cf, ax=ax, orientation='horizontal', label='PBC')

ax.tick_params(axis="x", colors="black")
ax.tick_params(axis="y", colors="black")
ax.set_xlabel("Azimuth in degree")
ax.set_ylabel("Elevation in degree")


pos = cb.ax.get_position()
cb.ax.set_position([
    pos.x0,
    pos.y0+.05,
    pos.width,
    pos.height
])
plt.savefig(os.path.join(OUTPUT_DIR, "pbc_vs_source_flexion.png"))

# %%
# --------------- Fig. 6: COLORATION METRICS: METRICS CLASS -------------------
fixed = HeadOrientationsMetrics(COL_NATURAL_FIXED, metric_keys=("pbc",),
                                comment='fixed')
head = HeadOrientationsMetrics(COL_NATURAL_HEAD, metric_keys=("pbc",),
                               comment='head')

flex_range_max = [15, -15]
bend_range_max = [-10, 10]

flex_range = flex_range_max[1] - flex_range_max[0]

gamma = np.deg2rad(np.arange(0, 361))

bend = bend_range_max[1] * np.sin(gamma)**2 * np.sign(np.sin(gamma))
flex = flex_range * ((1-np.cos(gamma)) / 2)**(5/4) - flex_range / 2

rom_rot = np.arange(-30, 40, 10)

# plot_coloration_map(fixed, np.arange(0, 70, 10), (0, 25),
#                     rom_fill=(bend, -flex),
#                     rom_fill_rotation=rom_rot)

print("McKenzie percieved binaural coloration: natural vs fixed")
plot_coloration_map_subplots(fixed, np.arange(0, 70, 10), (0, 80),
                             rom_fill=(bend, -flex),
                             rom_fill_rotation=rom_rot,
                             cols=3,
                             aggregate='upper_95',
                             figsize=(10, 11),
                             output_file=os.path.join(OUTPUT_DIR,
                                                      "coloration_head.png"))


print("McKenzie percieved binaural coloration: natural vs head")
plot_coloration_map_subplots(head, np.arange(0, 70, 10), (0, 80),
                             rom_fill=(bend, -flex),
                             rom_fill_rotation=rom_rot,
                             cols=3,
                             aggregate='upper_95',
                             figsize=(10, 11),
                             output_file=os.path.join(OUTPUT_DIR,
                                                      "coloration_fixed.png"))


# %%
# ----------------------- Fig. 7: GREAT CIRCLE DISTANCE -----------------------
def great_circle_distance(m):
    az1 = m[:, 0]
    el1 = m[:, 1]
    az2 = m[:, 2]
    el2 = m[:, 3]
    az1, el1, az2, el2 = np.radians([az1, el1, az2, el2])
    a = np.sin((el1 - el2) / 2)**2 + \
        np.cos(el1) * np.cos(el2) * np.sin((az1 - az2) / 2)**2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(a, 0, 1))))


cmap = mcolors.LinearSegmentedColormap.from_list(
    'blue_white_red',
    ['blue', 'white', 'red'],
    N=256,
)

case = 'natural_natural'
matrix_dir = LOC_MATRIX_DIR_TEMPLATE.format(case=case)
b, e, a = [0, 55, 0]
file = f'matrix_bend_{b}elev_{e}azim{a}.mat'
loc_matrix = sc.io.loadmat(os.path.join(matrix_dir, file))

loc_matrix = loc_matrix['prediction_matrix'].reshape((200, 1000, 8))
loc_matrix = np.mean(loc_matrix, axis=0)

coords = pf.Coordinates.from_spherical_elevation(loc_matrix[:, 0]/180*np.pi,
                                                 loc_matrix[:, 1]/180*np.pi, 1)

fig = plt.figure(dpi=300)

ax, cf, cb = spharpy.plot.pcolor_map(coords,
                                     great_circle_distance(loc_matrix),
                                     limits=(0, 100),
                                     colorbar=False)
ax.tick_params(axis="x", colors="black")
ax.tick_params(axis="y", colors="black")
ax.set_xlabel('Azimuth in degree')
ax.set_ylabel('Elevation in degree')

cb = plt.colorbar(cf, ax=ax, orientation='horizontal', label='GCD in degree')
print(f"GCD max: {cb.norm.vmax:.2f}")

pos = cb.ax.get_position()
cb.ax.set_position([pos.x0, pos.y0 + .05, pos.width, pos.height])

plt.title(f"{case}\nbend: {b}; elev: {e}, azimuth: {a}")
plt.savefig(os.path.join(OUTPUT_DIR, "gcd_vs_source_flexion_.png"))

# %%
# ------------- APP A, Fig. 8: SPECTRAL DIFFERENCE: HEAD - NATURAL ------------
orientations = [[[0], [0, 20, 55], [0]],
                [[0], [0, -20, -55], [0]],
                [[0, -20, -40], [0], [0]],
                [[0], [0], [0, 30, 60]]]

labels = ['flex', 'ext', 'bend', 'rot']
sort = ['ascending', 'descending', 'descending', 'ascending']


for id, orientation in enumerate(orientations):
    ho = Dataset.get_head_orientations(orientation[0],
                                       orientation[1],
                                       orientation[2])

    fp_out = os.path.join(OUTPUT_DIR, f'sd_head_{labels[id]}.png')
    fig = plt.figure(figsize=(13, 5), dpi=300)
    subplot_spectral_difference(ho, ho_head, db_threshold=1,
                                sort=sort[id], limits=(-20, 20), ear='left',
                                plane='median', columns=3,
                                output_file=fp_out)

# %%
# ------------- APP B, Fig. 9: SPECTRAL DIFFERENCE: FIXED - NATURAL -----------
orientations = [[[0], [0, 20, 55], [0]],
                [[0], [0, -20, -55], [0]],
                [[0, -20, -40], [0], [0]],
                [[0], [0], [0, 30, 60]]]

labels = ['flex', 'ext', 'bend', 'rot']
sort = ['ascending', 'descending', 'descending', 'ascending']


for id, orientation in enumerate(orientations):
    ho = Dataset.get_head_orientations(orientation[0],
                                       orientation[1],
                                       orientation[2])

    fp_out = os.path.join(OUTPUT_DIR, f'sd_fixed_{labels[id]}.png')
    fig = plt.figure(figsize=(13, 5), dpi=300)
    subplot_spectral_difference(ho, ho_fixed, db_threshold=1,
                                sort=sort[id], limits=(-20, 20), ear='left',
                                plane='median', columns=3,
                                output_file=fp_out)
