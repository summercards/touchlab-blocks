"""Palm-supported cylindrical grip with a common rigid contact pose."""
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
from mathutils import Matrix


RADIUS = 32.
AXIS_X = -91.
WRIST = np.array([182., 0., 182.])
FRAME_COUNT = 180
SAMPLES = 120
DIGITS = ('index', 'middle', 'ring', 'little', 'thumb')
LABELS = ('食指', '中指', '无名指', '小指', '拇指')
MARKERS = [(1, '合手'), (31, '贴住'), (48, '加力'), (83, '握紧'),
           (104, '卸力'), (142, '保持接触'), (158, '张手')]


def settings(scene):
    def unit(key):
        return max(0., min(1., float(scene[key])))
    return SimpleNamespace(
        mode='grip', rigid=bool(scene['clay_rigid']), demo=bool(scene['clay_grip_demo']),
        wrap=unit('clay_wrap'), force=unit('clay_finger_force'),
        mass_kg=max(.1, min(2., float(scene['clay_mass_kg']))),
        weights=tuple(unit('clay_force_'+digit) for digit in DIGITS),
        overlap=max(0., min(2., float(scene['clay_overlap']))),
    )


def smooth(value):
    phase = np.clip(value, 0., 1.)
    return phase * phase * (3. - 2. * phase)


def drive(frame, cfg):
    if not cfg.demo:
        return cfg.wrap, cfg.force, cfg.force
    wrap = .18 + .82 * (smooth((frame-1)/30.) - smooth((frame-158)/22.))
    command = cfg.force * (smooth((frame-48)/35.) - smooth((frame-104)/38.))
    if cfg.rigid:
        return wrap, command, 0.
    position = velocity = 0.
    step = 1./240.
    stiffness = 390.
    damping = 1.35 * np.sqrt(stiffness * cfg.mass_kg)
    times = np.arange(0, 4 * (frame-1)) * .25 + 1.
    targets = cfg.force * (smooth((times-48)/35.) - smooth((times-104)/38.))
    for target in targets:
        velocity += step * (stiffness * (target-position) - damping * velocity) / cfg.mass_kg
        position += step * velocity
    return wrap, command, min(1., max(0., position))


def cylinder():
    angle = np.arange(SAMPLES) * (2.*np.pi/SAMPLES)
    bevel = np.linspace(0., np.pi/2., 7)[1:]
    ends = 108. + 5.*np.sin(bevel)
    rounded = RADIUS - 5.*(1.-np.cos(bevel))
    axis = np.r_[-ends[::-1], np.linspace(-108., 108., 109), ends]
    rest = np.r_[rounded[::-1], np.full(109, RADIUS), rounded][:, None]
    grid = np.arange(len(axis)*SAMPLES).reshape(-1, SAMPLES)
    lower, upper = grid[:-1].ravel(), grid[1:].ravel()
    adjacent = np.roll(grid, -1, axis=1)
    left, right = adjacent[:-1].ravel(), adjacent[1:].ravel()
    faces = np.vstack((np.column_stack((lower, upper, left)),
                       np.column_stack((left, upper, right)),
                       np.column_stack((np.full(SAMPLES, grid.size), grid[0], adjacent[0])),
                       np.column_stack((np.full(SAMPLES, grid.size+1), adjacent[-1], grid[-1]))))
    return axis, rest, np.cos(angle), np.sin(angle), faces


def digit_frame(part, thumb, flip):
    if not thumb:
        return flip @ part[1]
    direction = np.array([0., .385, .923])
    direction /= np.linalg.norm(direction)
    across = np.cross(direction, [1., 0., 0.])
    return np.column_stack((across, direction, np.cross(across, direction)))


def stop_angles(part, root, basis, height, depth, thumb):
    angles = np.zeros(3)
    for joint, share in enumerate((.36, .82, 1.)):
        active = part[8][:, joint:].sum(axis=1) > 0.
        axial, normal, width = (value[active] for value in part[3:6])
        target = RADIUS + .16 - share*depth
        low = -.1 if thumb else 0.
        high = .12+.009*depth if thumb and joint == 0 else 1.86
        for _ in range(15):
            angles[joint] = (low+high) * .5
            flexion = -np.cumsum(angles)
            cosine, sine = np.cos(flexion), np.sin(flexion)
            local = np.column_stack((width, axial @ cosine - normal @ sine,
                                     axial @ sine + normal @ cosine))
            points = local @ basis.T + root
            squared = (points[:, 0]-AXIS_X)**2 + (points[:, 2]-height)**2
            if squared.min() < target**2:
                high = angles[joint]
            else:
                low = angles[joint]
        angles[joint] = low
    return angles


@lru_cache(maxsize=1)
def contact_model(flow, fixed):
    from . import clay_cycle as clay
    top = clay._get_topo(flow, fixed)
    palm = clay.SCALE * (top.bind @ clay.M_FLIP)
    base = palm[:top.parts[0][9].min()]
    clearance = np.sqrt(np.maximum(0., (RADIUS+.16)**2 - (base[:, 0]-AXIS_X)**2))
    height = (base[:, 2] + clearance).max()
    chains = []
    for index, part in enumerate(top.parts):
        thumb = index == 4
        root = clay.SCALE * (part[0] @ clay.M_FLIP)
        basis = clay.SCALE * digit_frame(part, thumb, clay.M_FLIP)
        opened = np.array([-.72, .10, .12] if thumb else [.14, .16, .13])
        stop = stop_angles(part, root, basis, height, 0., thumb)
        pressed = stop_angles(part, root, basis, height, 14., thumb)
        chains.append((root, basis @ part[1].T, opened, stop, pressed))
    return top, palm, height, chains, cylinder()


def blur(field):
    neighbors = np.roll(field, 1, axis=1) + np.roll(field, -1, axis=1)
    neighbors[1:] += field[:-1]
    neighbors[:-1] += field[1:]
    neighbors[[0,-1]] += field[[0,-1]]
    return .36*field + .16*neighbors


def compress(hand, heights, axis, rest, allowance):
    inside = (hand[:, 1] >= -108.) & (hand[:, 1] <= 108.)
    points = hand[inside]
    axial = (points[:, 1]+108.)/2. + 6
    horizontal = points[:, 0]-AXIS_X
    vertical = points[:, 2]-np.interp(points[:, 1], axis, heights)
    angular = np.arctan2(vertical, horizontal)*(SAMPLES/(2.*np.pi))
    radius = np.hypot(horizontal, vertical) + allowance[inside]
    slope = 1.65
    limit = np.full((len(axis), SAMPLES), RADIUS + 18.)
    for row in (np.floor(axial).astype(int), np.ceil(axial).astype(int)):
        for col in (np.floor(angular).astype(int), np.ceil(angular).astype(int)):
            distance = np.abs(row-axial) + np.abs(col-angular)
            np.minimum.at(limit, (row, col % SAMPLES), radius + slope*distance - .76)
    for _ in range(9):
        adjacent = np.minimum(np.roll(limit, -1, axis=1), np.roll(limit, 1, axis=1))
        adjacent[1:] = np.minimum(adjacent[1:], limit[:-1])
        adjacent[:-1] = np.minimum(adjacent[:-1], limit[1:])
        limit = np.minimum(limit, adjacent + slope)
    limit = .5 * (limit + blur(limit))
    surface = np.minimum(rest, limit)
    for _ in range(5):
        surface = np.minimum(limit, rest + blur(surface-rest))
    pressure = rest-surface
    for _ in range(16):
        pressure = blur(pressure)
    mobility = (1.-smooth((np.abs(axis)-70.)/35.))[:, None]
    mobility = mobility * (.18+np.tanh(pressure/2.5)) * smooth((limit-surface)/5.)
    area = (rest**2).sum() * SAMPLES
    for _ in range(6):
        loss = area - (surface**2).sum()
        expansion = loss / max(1., 2.*(surface*mobility).sum())
        surface = np.minimum(limit, surface + expansion*mobility)
        surface = np.minimum(limit, rest + blur(surface-rest))
    return surface


class Grip:
    def __init__(self, cfg):
        from . import flow, fixed
        self.top, self.palm, self.height, self.chains, self.grid = contact_model(flow, fixed)
        self.frame = 0
        self.signature = None
        self.stats = None

    def evaluate(self, frame, cfg, wrist):
        wrap, command, response = drive(frame, cfg)
        pressure = np.zeros(5) if cfg.rigid else response * np.array(cfg.weights)
        hand = self.palm.copy()
        allowance = np.zeros(len(hand))
        for part, chain, load in zip(self.top.parts, self.chains, pressure):
            root, transform, opened, stop, pressed = chain
            angles = opened + wrap * (stop-opened + load*(pressed-stop))
            points = self.top.flow.finger_xyz(part, np.zeros(3), np.eye(3), -angles, 0.)
            hand[part[9]] = (points-part[0]) @ transform.T + root
            grid_bias = .64 * smooth(load * wrap / .34)
            allowance[part[9]] = cfg.overlap * smooth(load * wrap) - grid_bias
        if wrap < 1.:
            thumb = self.top.parts[-1][9]
            pivot = self.chains[-1][0]
            opposition = np.array(Matrix.Rotation(-.8*(1.-wrap), 3, 'X'))
            hand[thumb] = (hand[thumb]-pivot) @ opposition.T + pivot
        axis, rest, cosine, sine, faces = self.grid
        heights = np.full(len(axis), self.height)
        radius = rest
        if not cfg.rigid:
            weight = cfg.mass_kg * 9.81
            extension = np.maximum(0., (np.abs(axis)-69.)/44.)
            bend = extension**2 * (6.-4.*extension+extension**2) / 3.
            heights -= .15*np.tanh(weight/12.) + 21.*np.tanh(weight/18.)*bend
            radius = compress(hand, heights, axis, rest, allowance)
        points = np.empty((len(axis), SAMPLES, 3))
        points[:, :, 0] = AXIS_X + radius*cosine
        points[:, :, 1] = axis[:, None]
        points[:, :, 2] = heights[:, None] + radius*sine
        ends = np.column_stack((np.full(2, AXIS_X), axis[[0,-1]], heights[[0,-1]]))
        body = np.vstack((points.reshape(-1, 3), ends))
        self.frame = frame
        self.stats = dict(force=command, wrap=wrap, dent=float((rest-radius)[:, :SAMPLES//2].max()),
                          sag=float(self.height-heights[0]), weight=cfg.mass_kg*9.81)
        return body+WRIST, faces, hand+WRIST, WRIST, 0
