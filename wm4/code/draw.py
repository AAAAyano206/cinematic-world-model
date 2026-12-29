"""Perspective comparison plate for the 120 Hz, 28-channel teacher export."""

import cv2 as cv
import numpy as np


WIDTH, HEIGHT = 768, 432
FPS, CG = 120, 0.56
SCENE_TOP, SCENE_BOTTOM = 52, 321
AA = cv.LINE_AA
PAPER = (231, 239, 245)
MUTED = (151, 173, 192)
A_COLOR = (205, 199, 92)
B_COLOR = (98, 166, 239)
TRIP_COLOR = (72, 174, 255)
ROOF_COLOR = (142, 116, 255)
INK = (28, 21, 16)
OUTLINE = (45, 37, 28)
GLASS = (86, 64, 46)
RUBBER = (38, 34, 30)
RIM = (172, 159, 143)
ROOF_STATIONS = np.array([[-1.10, 0.61], [-1.10, -0.61], [0.53, 0.61], [0.53, -0.61]])
WHEEL_X = (1.568, 1.568, -1.232, -1.232)
WHEEL_Y = (0.86, -0.86, 0.86, -0.86)
LIGHT = np.array([0.31, -0.57, 0.76])
FONT = cv.FONT_HERSHEY_SIMPLEX


def _rotation(yaw, pitch, roll):
    cy, cp, cr = np.cos([yaw, pitch, roll])
    sy, sp, sr = np.sin([yaw, pitch, roll])
    return np.array([
        [cy * cp, -cy * sp * sr - sy * cr, -cy * sp * cr + sy * sr],
        [sy * cp, -sy * sp * sr + cy * cr, -sy * sp * cr - cy * sr],
        [sp, cp * sr, cp * cr],
    ])


class _Camera:
    def __init__(self, i):
        # This preset is shared by every sequence and both curb settings.
        t = i / FPS
        x = 23.0 + 25.0 * t - 0.85 * max(0.0, t - 1.5) ** 2
        late = float(np.clip((t - 2.5) / 1.45, 0.0, 1.0))
        late = late * late * (3.0 - 2.0 * late)
        x += 2.8 * late
        y = -1.25 + 1.65 * t - 0.65 * late
        self.focal = 625.0 - 80.0 * late
        self.screen_y = 194.0 - 15.0 * late
        blend = min(1.0, max(0.0, (t - 1.0) / 1.4))
        blend = blend * blend * (3.0 - 2.0 * blend)
        target = np.array([x, y, 0.45])
        self.eye = target + [7.4 - 3.1 * blend, -10.4 - 0.85 * blend, 5.5 - 0.35 * blend]
        forward = target - self.eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        self.basis = np.array([right, np.cross(right, forward), forward])
        self.center_x = x

    def camera_points(self, points):
        return (np.asarray(points) - self.eye) @ self.basis.T

    def screen(self, local):
        xy = local[:, :2] * (self.focal / local[:, 2:3])
        return np.rint(xy * [1, -1] + [WIDTH / 2, self.screen_y]).astype(np.int32)

    def clip(self, points, closed=True):
        points = self.camera_points(points)
        clipped = []
        count = len(points)
        for j in range(count if closed else count - 1):
            start, end = points[j], points[(j + 1) % count]
            if start[2] >= 0.7:
                clipped.append(start)
            if (start[2] >= 0.7) != (end[2] >= 0.7):
                clipped.append(start + (end - start) * ((0.7 - start[2]) / (end[2] - start[2])))
        if not closed and points[-1, 2] >= 0.7:
            clipped.append(points[-1])
        return np.asarray(clipped)


def _text(im, value, x, y, size=0.42, color=PAPER, thickness=1):
    cv.putText(im, value, (int(x), int(y)), FONT, size, color, thickness, AA)


def _line(im, cam, points, color, thickness=1):
    local = cam.clip(points, closed=False)
    if len(local) >= 2:
        cv.polylines(im, [cam.screen(local)], False, color, thickness, AA)


def _poly(im, cam, points, color):
    local = cam.clip(points)
    if len(local) >= 3:
        cv.fillConvexPoly(im, cam.screen(local), color, AA)


def _road(im, cam):
    top = np.array([57, 48, 38])
    bottom = np.array([91, 78, 62])
    alpha = np.linspace(0, 1, HEIGHT)[:, None]
    im[:] = (top + (bottom - top) * alpha)[:, None].astype(np.uint8)
    center = int(cam.center_x)
    for x in range(center - 23, center + 37):
        tint = (107, 92, 75) if x % 5 == 0 else (94, 80, 64)
        _line(im, cam, [(x, -23, 0), (x, 27, 0)], tint)
    for y in range(-23, 28):
        tint = (107, 92, 75) if y % 5 == 0 else (94, 80, 64)
        _line(im, cam, [(center - 23, y, 0), (center + 36, y, 0)], tint)
    for y in (-4.3, 4.3):
        _line(im, cam, [(center - 23, y, 0), (center + 36, y, 0)], (121, 107, 90))
    for x in range((center - 23) // 7 * 7, center + 37, 7):
        _line(im, cam, [(x, 0, 0), (x + 2.5, 0, 0)], (149, 136, 121), 2)


def _face(faces, points, base, cam, normal=None, bias=0.0, rim=True):
    points = np.asarray(points)
    world_normal = np.cross(points[1] - points[0], points[2] - points[0]) if normal is None else normal
    length = np.linalg.norm(world_normal)
    if length < 1e-8:
        return
    world_normal = world_normal / length
    if (cam.eye - points[0]) @ world_normal <= 0:
        return
    local = cam.clip(points)
    if len(local) < 3:
        return
    shade = 0.61 + 0.39 * max(0.0, world_normal @ LIGHT)
    tint = tuple(int(c * shade) for c in base)
    faces.append((float(local[:, 2].mean()) + bias, cam.screen(local), tint, rim))


def _curb(im, cam, active):
    angle = 0.7926187471506534
    along = np.array([np.cos(angle), np.sin(angle), 0.0])
    inward = np.array([along[1], -along[0], 0.0])
    origin = np.array([63.913088, -0.495379, 0.0])
    corners = np.array([
        origin + station * along + offset * inward + [0, 0, z]
        for z in (0.0, 0.37731352)
        for station, offset in (
            (-0.9811172, 0.615 * z), (0.9811172, 0.615 * z),
            (0.9811172, 0.46701759), (-0.9811172, 0.46701759),
        )
    ])
    faces = []
    for j in range(4):
        k = (j + 1) % 4
        _face(faces, corners[[j, j + 4, k + 4, k]], (89, 136, 161), cam)
    _face(faces, corners[[7, 6, 5, 4]], (137, 176, 202), cam)
    _paint(im, faces)
    _line(im, cam, corners[[4, 5]] + [0, 0, 0.007], TRIP_COLOR if active else (139, 189, 233), 2)


def _paint(im, faces):
    for _, pts, tint, outline in sorted(faces, key=lambda face: face[0], reverse=True):
        cv.fillConvexPoly(im, pts, tint, AA)
        if outline:
            cv.polylines(im, [pts], True, OUTLINE, 1, AA)


def _car(faces, row, color, cam, door=0.0, roof=None):
    orient = _rotation(*row[3:6])
    position = np.array([row[0], row[1], row[2] + CG])
    if roof is None:
        roof = np.zeros(4)

    def world(points):
        points = np.asarray(points, dtype=float).copy()
        points[:, 2] -= CG
        return points @ orient.T + position

    def face(points, color, normal=None, bias=0.0, rim=True):
        _face(faces, world(points), color, cam, None if normal is None else orient @ normal, bias, rim)

    # Cross-sections of the bumper, beltline and hood. The body spans both axle centers.
    sections = [
        (-2.13, 0.68, 0.23, 0.67),
        (-1.91, 0.88, 0.23, 0.82),
        (-0.65, 0.91, 0.23, 0.84),
        (0.42, 0.93, 0.23, 0.81),
        (1.75, 0.90, 0.22, 0.73),
        (2.22, 0.79, 0.22, 0.62),
    ]
    section_x, section_w, section_low, section_high = np.asarray(sections).T
    front_axle, rear_axle = WHEEL_X[0], WHEEL_X[2]
    arches = np.array([-0.388, -0.375, -0.34, -0.265, -0.14, 0, 0.14, 0.265, 0.34, 0.375, 0.388])
    xs = np.unique(np.r_[section_x, front_axle + arches, rear_axle + arches])
    rings = []
    for x in xs:
        width = np.interp(x, section_x, section_w)
        low = np.interp(x, section_x, section_low)
        high = np.interp(x, section_x, section_high)
        axle_gap = min(abs(x - front_axle), abs(x - rear_axle))
        arch = np.interp(axle_gap, [0, 0.14, 0.265, 0.34, 0.375, 0.388],
                         [0.674, 0.650, 0.574, 0.483, 0.350, low])
        floor = max(low, arch)
        shoulder = max(0.51, floor)
        inward = door * np.interp(x, [-1.0, -0.60, 0.42, 0.69], [0.0, 1.0, 1.0, 0.0])
        low_width = width * np.interp(floor, [low, 0.51, high], [0.91, 1, 0.96])
        rings.append(np.array([
            [x, -low_width, floor], [x, -width, shoulder], [x, -width * 0.96, high],
            [x, width * 0.96, high], [x, width - inward, shoulder], [x, low_width, floor],
        ]))
    for rear, front in zip(rings[:-1], rings[1:]):
        for k in (0, 1, 2, 3, 4):
            paint = color if k in (1, 2, 3) else tuple(int(c * 0.75) for c in color)
            face([rear[k], front[k], front[k + 1], rear[k + 1]], paint, rim=False)
    face(rings[0], tuple(int(c * 0.86) for c in color), [-1, 0, 0])
    face(rings[-1], color, [1, 0, 0])
    face([(-2.12, -0.69, 0.23), (-2.12, 0.69, 0.23), (2.19, 0.69, 0.22), (2.19, -0.69, 0.22)],
         (72, 68, 62), [0, 0, -1], 0.02)
    for lateral in (-0.4, 0.4):
        face([(-1.88, lateral - 0.045, 0.218), (-1.88, lateral + 0.045, 0.218),
              (1.94, lateral + 0.045, 0.21), (1.94, lateral - 0.045, 0.21)],
             (112, 111, 102), [0, 0, -1], -0.04, False)
    face([(-1.68, -0.24, 0.20), (-1.68, 0.10, 0.20), (-1.16, 0.10, 0.20), (-1.16, -0.24, 0.20)],
         (130, 124, 110), [0, 0, -1], -0.07, False)

    rear_deck = np.array([[-1.79, 0.74, 0.83], [-1.79, -0.74, 0.83]])
    front_deck = np.array([[0.96, 0.78, 0.79], [0.96, -0.78, 0.79]])
    cap = np.c_[ROOF_STATIONS, np.array([1.37, 1.37, 1.42, 1.42]) - roof]
    face(cap[[1, 3, 2, 0]], color, [0, 0, 1])
    face([rear_deck[1], rear_deck[0], cap[0], cap[1]], GLASS, [-0.55, 0, 0.64], -0.03)
    face([front_deck[0], front_deck[1], cap[3], cap[2]], (111, 85, 64),
         [0.63, 0, 0.55], -0.03)
    glass_top = cap[[2, 3]]
    glass_bottom = front_deck
    reflection_top = glass_top + 0.17 * (glass_bottom - glass_top)
    reflection_bottom = glass_top + 0.32 * (glass_bottom - glass_top)
    face([reflection_bottom[0], reflection_bottom[1], reflection_top[1], reflection_top[0]],
         (133, 109, 84), [0.63, 0, 0.55], -0.09, False)
    for side, j in ((1, 0), (-1, 1)):
        rear, front = rear_deck[j], front_deck[j]
        top_r, top_f = cap[j], cap[j + 2]
        normal = [0, side, 0.25]
        face([rear, front, top_f, top_r], GLASS, normal, -0.02)
        p = 0.39
        bottom_pillar = rear + (front - rear) * (p + 0.15)
        top_pillar = top_r + (top_f - top_r) * p
        offset = np.array([0.036, 0, 0])
        face([bottom_pillar - offset, bottom_pillar + offset, top_pillar + offset, top_pillar - offset],
             OUTLINE, normal, -0.19, False)
        gloss = np.array([0, side * 0.006, 0.005])
        face([top_r, top_f, top_f + [0.007, side * 0.013, -0.045], top_r + [-0.01, side * 0.013, -0.045]]
             + gloss, (129, 104, 76), normal, -0.18, False)
        for x in (-0.61, 0.38):
            y = side * (0.92 - (door if side == 1 else 0.0))
            face([(x - 0.10, y, 0.69), (x + 0.13, y, 0.69), (x + 0.13, y, 0.73), (x - 0.10, y, 0.73)],
                 (166, 165, 148), [0, side, 0], -0.10, False)
        face([(0.64, side * 0.80, 0.79), (0.78, side * 1.06, 0.80), (0.55, side * 1.06, 0.83),
              (0.48, side * 0.82, 0.83)], color, [0, 0, 1], -0.12)

    for side in (-1, 1):
        for x, tint, z in ((2.225, (229, 244, 248), 0.52), (-2.135, (62, 76, 247), 0.55)):
            face([(x, side * 0.47, z), (x, side * 0.77, z), (x, side * 0.77, z + 0.085),
                  (x, side * 0.47, z + 0.085)], tint, [np.sign(x), 0, 0], -0.18)
    face([(2.228, -0.43, 0.35), (2.228, 0.43, 0.35), (2.228, 0.43, 0.51), (2.228, -0.43, 0.51)],
         (48, 43, 39), [1, 0, 0], -0.16)

    # The exported tire points use static compression about the same CG.
    angle = np.arange(18) * (2.0 * np.pi / 18)
    for k, (x, y, phase) in enumerate(zip(WHEEL_X, WHEEL_Y, row[6:10])):
        side = np.sign(y)
        z = 0.33 - 1550.0 * 9.81 * (0.22 if k < 2 else 0.28) / 285000.0
        inner, outer = y - 0.12 * side, y + 0.115 * side

        def ring(radius, lateral, angles=angle):
            return np.column_stack((x + np.cos(angles) * radius,
                                    np.full(len(angles), lateral), z + np.sin(angles) * radius))

        a, b = ring(0.326, inner), ring(0.326, outer)
        for j in range(len(angle)):
            nxt = (j + 1) % len(angle)
            mid = angle[j] + np.pi / len(angle)
            face([a[j], b[j], b[nxt], a[nxt]], RUBBER, [np.cos(mid), 0, np.sin(mid)], rim=False)
        face(a, RUBBER, [0, -side, 0], rim=False)
        face(b, (52, 47, 42), [0, side, 0], -0.01, False)
        face(ring(0.228, outer + side * 0.004), (74, 66, 53), [0, side, 0], -0.025, False)
        for spoke in -phase + np.arange(5) * (2.0 * np.pi / 5):
            blade = np.vstack((
                ring(0.067, outer + side * 0.007, [spoke - 0.22]),
                ring(0.213, outer + side * 0.007, [spoke - 0.09, spoke + 0.09]),
                ring(0.067, outer + side * 0.007, [spoke + 0.22]),
            ))
            face(blade, RIM, [0, side, 0], -0.05, False)
        face(ring(0.071, outer + side * 0.009), (192, 184, 169), [0, side, 0], -0.065, False)


def _shadow(im, cam, row):
    angle = np.arange(20) * (2 * np.pi / 20)
    basis = _rotation(row[3], 0, 0)
    points = np.column_stack((2.40 * np.cos(angle), 0.98 * np.sin(angle), np.zeros(20)))
    points = points @ basis.T + [row[0], row[1], 0]
    _poly(im, cam, points, (53, 46, 38))


def _trail(im, cam, seq, i):
    first = max(i - 48, 0)
    history = seq[first:i + 1:3, :2]
    for a, b in zip(history[:-1], history[1:]):
        _line(im, cam, [np.r_[a, 0.013], np.r_[b, 0.013]], (155, 156, 99), 2)


def _label_car(im, cam, row, letter, tint):
    local = cam.camera_points([[row[0], row[1], max(0.32, row[2]) + 1.67]])
    if local[0, 2] <= 0.7:
        return
    x, y = cam.screen(local)[0]
    if 18 <= x <= WIDTH - 18 and SCENE_TOP <= y <= SCENE_BOTTOM - 18:
        y = max(y, SCENE_TOP + 15)
        cv.rectangle(im, (x - 11, y - 12), (x + 11, y + 7), INK, -1)
        cv.rectangle(im, (x - 11, y - 12), (x + 11, y + 7), tint, 1, AA)
        _text(im, letter, x - 5, y + 3, 0.45, tint, 1)


def _footer(im, sequence, i):
    row = sequence[i]
    im[SCENE_BOTTOM:] = INK
    cv.line(im, (0, SCENE_BOTTOM), (WIDTH, SCENE_BOTTOM), (130, 113, 90), 1, AA)
    for x in (188, 404):
        cv.line(im, (x, 337), (x, 412), (72, 58, 45), 1, AA)

    roll = round(float(np.degrees(row[5])), 1) or 0.0
    _text(im, "A  /  ROLL", 20, 347, 0.44, MUTED)
    _text(im, f"{roll:+.1f}", 20, 387, 1.00, A_COLOR, 2)
    _text(im, "DEG", 137, 385, 0.39, MUTED)
    cv.line(im, (21, 405), (164, 405), (83, 68, 54), 1, AA)
    cv.line(im, (92, 401), (92, 409), MUTED, 1, AA)
    roll_x = int(round(92 + 70 * np.clip(roll / 180.0, -1.0, 1.0)))
    cv.circle(im, (roll_x, 405), 4, A_COLOR, -1, AA)

    _text(im, "A  /  PERMANENT SET", 205, 347, 0.44, MUTED)
    _text(im, "DOOR", 205, 373, 0.38, MUTED)
    _text(im, "ROOF MAX", 293, 373, 0.38, MUTED)
    _text(im, f"{row[20] * 1000:.1f}", 205, 400, 0.75, PAPER, 2)
    _text(im, f"{max(row[21:25]) * 1000:.1f}", 293, 400, 0.75, PAPER, 2)
    _text(im, "mm", 354, 399, 0.38, MUTED)

    _text(im, "CONTACT  /  INTERVAL FLAGS", 421, 347, 0.44, MUTED)
    for x, name, load, tint in zip(
        (421, 530, 638), ("BODY", "CURB", "ROOF"), row[25:28], (B_COLOR, TRIP_COLOR, ROOF_COLOR)
    ):
        cv.circle(im, (x + 4, 369), 3, tint if load > 0.0 else (83, 68, 54), -1, AA)
        _text(im, name, x + 13, 373, 0.38, MUTED)
        _text(im, "ON" if load>0 else "--", x, 400, 0.69, tint if load > 0.0 else PAPER, 2)

    # Keep narrow contact pulses readable at lower playback rates. One tick
    # comes from one recorded interval, with brighter color before the cursor.
    start, end = 422, 748
    for channel, (y, color) in enumerate(zip((411, 415, 419), (B_COLOR, TRIP_COLOR, ROOF_COLOR)), 25):
        cv.line(im, (start, y), (end, y), (64, 51, 41), 1)
        active = np.flatnonzero(sequence[:i+1, channel] > 0)
        for frame in active:
            mark = start + round((end - start) * int(frame) / 479)
            tint = color if frame <= i else tuple(int(c * 0.42) for c in color)
            cv.line(im, (mark, y), (mark, y + 1), tint, 1)
    cursor = start + round((end - start) * i / 479)
    cv.line(im, (cursor, 409), (cursor, 421), PAPER, 1)
    cv.line(im, (0, 429), (WIDTH - 1, 429), (78, 60, 45), 1, AA)
    cv.line(im, (0, 429), (int((WIDTH - 1) * i / 479), 429), A_COLOR, 2, AA)


def draw(s, i, curb, title):
    """Render frame i as a (432, 768, 3) BGR uint8 image. No external state."""
    sequence = np.asarray(s)
    if sequence.shape != (480, 28):
        raise ValueError("s must have shape (480, 28)")
    if not isinstance(i, (int, np.integer)) or not 0 <= i < FPS * 4:
        raise IndexError("i must be an integer in [0, 479]")
    row = sequence[i]
    cam = _Camera(i)
    im = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
    _road(im, cam)
    _trail(im, cam, sequence, i)
    _shadow(im, cam, row[:10])
    _shadow(im, cam, row[10:20])
    if curb:
        _curb(im, cam, row[26] > 0.0)
    faces = []
    _car(faces, row[10:20], B_COLOR, cam)
    _car(faces, row[:10], A_COLOR, cam, row[20], row[21:25])
    _paint(im, faces)
    _label_car(im, cam, row[:10], "A", A_COLOR)
    _label_car(im, cam, row[10:20], "B", B_COLOR)

    im[:SCENE_TOP] = INK
    cv.line(im, (0, SCENE_TOP), (WIDTH, SCENE_TOP), (130, 113, 90), 1, AA)
    available = 450
    size = min(0.69, 0.69 * available / max(1, cv.getTextSize(str(title), FONT, 0.69, 2)[0][0]))
    _text(im, str(title), 20, 33, size, PAPER, 2)
    _text(im, "CURB PRESENT" if curb else "NO CURB", 490, 31, 0.42, TRIP_COLOR if curb else MUTED)
    _text(im, f"{i / FPS:05.3f} s   F{i:03}", 618, 32, 0.49, PAPER)
    _footer(im, sequence, i)
    return im
