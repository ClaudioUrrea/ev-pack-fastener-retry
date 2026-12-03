"""Kinematic verification in RoboDK 5.9.2 (PROTOCOL C: reach and travel times; NOT dynamics, NOT contact).

Run from a terminal with the robodk package (RoboDK opens automatically). If the open station has no robot, the
station file ev_pack_ur10e_kinematic_check.rdk next to this script (UR10e) is loaded.

REPRESENTATIVE LAYOUT (no published geometry exists for the reference pack):
  * Joint counts and their locations follow Qu et al. (2024), Automation 5(2):50-67, Sec. 2: 35 M5 screws along the
    top-cover edge, 4 M6 screws on the junction box (placed over module 4), 28 M6x95 bolts fixing the seven modules
    to the lower tray (4 per module), 14 busbar/cable nuts (2 per module).
  * Module size 646 x 184 x 130 mm: the only published size of a PHEV prismatic module found (Mitsubishi Outlander
    PHEV 8-cell module, second-life vendor listing evshop.eu, accessed 02-12-2026). Qu et al. state that their
    modules have the original dimensions but do not give them.
  * Pack envelope, gaps, heights, exact fastener coordinates and the robot base position are ASSUMED (constants
    below) and declared as such; every output row carries layout_source.
Two base positions along the long side serve one half of the pack each (a single UR10e cannot cover a 1.44 m pack
from one position with margin; Qu et al. used four robots). Each base visits its joints in the order of a disassembly sequence (cover -> junction box -> busbars -> module
bolts), with joint moves (MoveJ) between IK solutions seeded with the previous joint, choosing the free rotation
about the tool axis that needs the least joint motion. Reach is accepted only if forward kinematics reproduces the
pose (< 1 mm, < 0.5 deg). Travel time = T(prev, next) - T(prev) from Item.Update (move from home excluded).
Output: robodk_travel_times.csv next to this script.
"""
import csv, math, os
from robodk.robolink import Robolink, ITEM_TYPE_ROBOT
from robodk.robomath import transl, rotx, rotz, pose_angle_between

LAYOUT_SOURCE = ('REPRESENTATIVE - counts and locations: Qu et al. 2024; module 646x184x130 mm: Outlander PHEV '
                 'module (vendor listing); envelope, gaps, heights, coordinates and robot base: assumed')
# ------------------------------------------------------------------ representative geometry (mm, robot base frame)
MOD_L, MOD_W, MOD_H = 646.0, 184.0, 130.0      # module length (across the pack), width (along the pack), height
N_MOD, GAP = 7, 12.0                           # seven modules in series, side by side, 12 mm gaps (assumed)
WALL, TRAY_Z = 40.0, 20.0                      # side clearance to the casing; tray top height (assumed)
COVER_Z = TRAY_Z + MOD_H + 90.0                # cover flange height: module + busbar/cable space (assumed)
PACK_L = N_MOD * MOD_W + (N_MOD - 1) * GAP + 2 * WALL     # along x
PACK_W = MOD_L + 2 * WALL                                 # along y
X0 = -PACK_L / 2                               # pack centred on the robot x axis
Y0 = 300.0                                     # pack near edge 300 mm in front of the robot bases (assumed)
BASE_X = (-PACK_L / 4, PACK_L / 4)             # two base positions along the long side, one per half of the pack
                                               # (two cobots, as in the multi-robot cell of Qu et al., or a relocated base)
FLANGE = 15.0                                  # cover screws 15 mm outside the casing wall
REACH_UR10E = 1300.0                           # UR10e nominal reach (mm)

SPEED_MM_S, ACCEL_MM_S2 = 250.0, 1000.0
JOINT_SPEED_DEG_S, JOINT_ACCEL_DEG_S2 = 60.0, 120.0
APPROACH_MM = 50.0
POS_TOL_MM, ROT_TOL_DEG = 1.0, 0.5
TOOL_ROT_DEG = (0, 45, 90, 135, 180, -135, -90, -45)


def module_centre(m):
    x = X0 + WALL + m * (MOD_W + GAP) + MOD_W / 2
    return x, Y0 + PACK_W / 2


def joints_in_sequence():
    """(class, label, x, y, z) in disassembly order. Model classes: cover_screw (35 cover + 4 junction box),
    busbar_fastener (14), module_bolt (28)."""
    out = []
    # 35 cover screws evenly spaced along the cover perimeter (loop), just outside the casing
    x1, y1 = X0 - FLANGE, Y0 - FLANGE
    x2, y2 = X0 + PACK_L + FLANGE, Y0 + PACK_W + FLANGE
    per = 2 * ((x2 - x1) + (y2 - y1))
    for i in range(35):
        s = (i + 0.5) * per / 35
        for (ax, ay, bx, by) in ((x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)):
            seg = math.hypot(bx - ax, by - ay)
            if s <= seg:
                out.append(('cover_screw', f'cover_{i + 1}', ax + (bx - ax) * s / seg, ay + (by - ay) * s / seg, COVER_Z))
                break
            s -= seg
    # 4 junction-box screws over module 4 (Qu: the fourth module sits underneath the junction box), box 200 x 150 mm
    cx, cy = module_centre(3)
    for k, (dx, dy) in enumerate(((-100, -75), (100, -75), (100, 75), (-100, 75))):
        out.append(('cover_screw', f'junction_box_{k + 1}', cx + dx, cy + dy, TRAY_Z + MOD_H + 60.0))
    # 14 busbar/cable nuts: two terminals per module, 80 mm inside each module end, on top of the module
    for m in range(N_MOD):
        cx, cy = module_centre(m)
        for k, dy in enumerate((-(MOD_L / 2 - 80), (MOD_L / 2 - 80))):
            out.append(('busbar_fastener', f'busbar_m{m + 1}_{k + 1}', cx, cy + dy, TRAY_Z + MOD_H + 10.0))
    # 28 module bolts: four per module, on the end brackets (+/- 60 mm across the module width), bolt head on top
    for m in range(N_MOD):
        cx, cy = module_centre(m)
        for k, (dx, dy) in enumerate(((-60, -(MOD_L / 2 - 20)), (60, -(MOD_L / 2 - 20)), (60, MOD_L / 2 - 20), (-60, MOD_L / 2 - 20))):
            out.append(('module_bolt', f'module_m{m + 1}_{k + 1}', cx + dx, cy + dy, TRAY_Z + MOD_H))
    return out


STATION_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ev_pack_ur10e_kinematic_check.rdk')
RDK = Robolink()
robot = RDK.Item('UR10e', ITEM_TYPE_ROBOT)
if not robot.Valid() and os.path.exists(STATION_FILE):
    RDK.AddFile(STATION_FILE)
    robot = RDK.Item('UR10e', ITEM_TYPE_ROBOT)
if not robot.Valid():
    robots = RDK.ItemList(ITEM_TYPE_ROBOT)
    if len(robots) == 1:
        robot = robots[0]
    elif len(robots) > 1:
        robot = RDK.ItemUserPick('Select the UR10e', ITEM_TYPE_ROBOT)
if not robot.Valid():
    raise SystemExit("No robot in the open RoboDK station and no station file " + STATION_FILE + ".\n"
                     "In RoboDK: File > New Station; File > Open online library, search 'UR10e', click Open; run again.")
if 'ur10e' not in robot.Name().lower().replace(' ', ''):
    print(f"WARNING: using robot '{robot.Name()}', not a UR10e.")
print(f"Station: {RDK.ActiveStation().Name()} | robot: {robot.Name()}")
print(f"Representative layout: pack {PACK_L:.0f} x {PACK_W:.0f} mm, cover flange at z = {COVER_Z:.0f} mm, "
      f"{N_MOD} modules {MOD_L:.0f} x {MOD_W:.0f} x {MOD_H:.0f} mm")
robot.setSpeed(SPEED_MM_S, JOINT_SPEED_DEG_S, ACCEL_MM_S2, JOINT_ACCEL_DEG_S2)
ref = robot.Parent()


def prog_time(joint_list):
    prog = RDK.AddProgram('tmp_travel', robot)
    tgts = []
    for i, jv in enumerate(joint_list):
        t = RDK.AddTarget(f'tmp_t{i}', ref, robot); t.setAsJointTarget(); t.setJoints(jv)
        prog.MoveJ(t); tgts.append(t)
    valid, t_prog, dist, ratio, msg = prog.Update()
    for it in [prog] + tgts:
        it.Delete()
    return (t_prog if ratio >= 1.0 else float('nan')), msg


def ik(pose, seed):
    jv = robot.SolveIK(pose, seed)
    if len(jv.list()) < 6:
        return None
    fk = robot.SolveFK(jv)
    ok = math.dist(fk.Pos(), pose.Pos()) <= POS_TOL_MM and math.degrees(pose_angle_between(fk, pose)) <= ROT_TOL_DEG
    return jv if ok else None


def visit(seq_b, b, bx, rows):
    """Visit the joints served by base position b (x offset bx) in disassembly order."""
    prev_j, prev_ok, prev_cfg = robot.JointsHome(), None, None
    for cls, label, xw, y, z in seq_b:
        x = xw - bx                                   # coordinates relative to this base position
        best = None
        for a in TOOL_ROT_DEG:
            pose_a = transl(x, y, z) * rotx(math.pi) * rotz(math.radians(a))
            jv_a = ik(pose_a * transl(0, 0, -APPROACH_MM), prev_j)
            if jv_a is None or ik(pose_a, jv_a) is None:
                continue
            cost = max(abs(u - v) for u, v in zip(jv_a.list(), prev_j.list()))
            if best is None or cost < best[0]:
                best = (cost, jv_a)
        jv = None if best is None else best[1]
        ok = jv is not None
        travel, msg, cfg_change = float('nan'), '', False
        if ok:
            cfg = [round(v) for v in robot.JointsConfig(jv).list()]
            cfg_change = prev_cfg is not None and cfg != prev_cfg
            if prev_ok is not None:
                t1, m1 = prog_time([prev_ok])
                t2, m2 = prog_time([prev_ok, jv])
                travel = t2 - t1
                msg = '' if travel == travel else (m2 or m1)
            prev_ok, prev_j, prev_cfg = jv, jv, cfg
        rows.append(dict(cls=cls, joint=label, base=b + 1, x_mm=round(xw, 1), y_mm=round(y, 1), z_mm=round(z, 1),
                         reachable=ok, reach_fraction=round(math.dist((0.0, 0.0, 0.0), (x, y, z)) / REACH_UR10E, 3),
                         travel_s=travel, config_change=cfg_change, speed_mm_s=SPEED_MM_S, robodk_msg=msg,
                         layout_source=LAYOUT_SOURCE))


rows = []
seq = joints_in_sequence()
for b, bx in enumerate(BASE_X):
    seq_b = [j for j in seq if min(range(len(BASE_X)), key=lambda i: abs(j[2] - BASE_X[i])) == b]
    visit(seq_b, b, bx, rows)

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'robodk_travel_times.csv')
with open(out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
ok_t = [r['travel_s'] for r in rows if r['travel_s'] == r['travel_s']]
first = {min(i for i, r in enumerate(rows) if r['base'] == b) for b in {r['base'] for r in rows}}
n_nan = sum(1 for i, r in enumerate(rows) if i not in first and r['reachable'] and r['travel_s'] != r['travel_s'])
print('written', out, '| joints:', len(rows), '| unreachable:', sum(not r['reachable'] for r in rows),
      '| travel times missing:', n_nan, '| configuration changes:', sum(r['config_change'] for r in rows),
      '| max reach fraction: %.2f' % max(r['reach_fraction'] for r in rows))
if ok_t:
    print('travel s min/median/max: %.2f / %.2f / %.2f | total travel per pack (both bases): %.1f s'
          % (min(ok_t), sorted(ok_t)[len(ok_t) // 2], max(ok_t), sum(ok_t)))
