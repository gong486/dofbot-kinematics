"""Dofbot link0 → tool_center. Angles in radians, distances in metres."""

import numpy as np
from scipy.spatial.transform import Rotation

LOW = np.array([-np.pi, 0, -1.05, -0.16, -np.pi])
HIGH = np.array([np.pi, np.pi, 4.19, 3.30, np.pi])
# Joint origin and fixed RPY component from the simulation model.
# The small offsets and the rounded value 1.57 affect millimetre-level comparisons.
OFFSETS = np.array(
    [
        [0.073174, 0, 0.082],
        [0, -0.0183, 0.0255],
        [0, 0, 0.08285],
        [0, 0.0006, 0.08285],
        [-0.00216911459875, 0.018305, 0.081624],
    ]
)
AXES = np.eye(3)[[2, 1, 1, 1, 2]]
BIAS = np.array([1.57, -1.57, -1.57, -1.57, -1.57])
TCP = 0.095
RADIUS = 0.01 / np.deg2rad(5)


def batch(x, n):
    data = np.asarray(x, dtype=float)
    if data.ndim != 2 or data.shape[1] != n or not np.isfinite(data).all() or len(data) == 0:
        raise ValueError(f"Expected a finite, nonempty N x {n} array")
    return data


def forward(q, tool=TCP, jacobian=False):
    """Return [xyz, R[:,0], R[:,1], R[:,2]], optionally with a spatial Jacobian."""
    q = batch(q, 5)
    p = np.zeros((len(q), 3))
    rot = np.broadcast_to(np.eye(3), (len(q), 3, 3))
    origins, axes = [], []
    for i, (offset, axis) in enumerate(zip(OFFSETS, AXES)):
        p = p + rot @ offset
        if jacobian:
            origins.append(p)
            axes.append(rot @ axis)
        rot = rot @ Rotation.from_rotvec((q[:, i, None] + BIAS[i]) * axis).as_matrix()
    p = p + tool * rot[:, :, 2]
    pose = np.column_stack([p, rot.transpose(0, 2, 1).reshape(-1, 9)])
    if not jacobian:
        return pose
    angular = np.stack(axes, axis=1)
    linear = np.cross(angular, p[:, None, :] - np.stack(origins, axis=1))
    return pose, np.concatenate([linear, angular], axis=2).transpose(0, 2, 1)


def residual(target, pose):
    """Spatial orientation error, expressed in the base frame."""
    if target.shape != pose.shape:
        raise ValueError("Target and pose batches must match")
    delta = target[:, 3:].reshape(-1, 3, 3).transpose(0, 2, 1) @ pose[:, 3:].reshape(-1, 3, 3)
    return np.column_stack([target[:, :3] - pose[:, :3], Rotation.from_matrix(delta).as_rotvec()])


def errors(target, pose):
    e = residual(target, pose)
    return np.linalg.norm(e[:, :3], axis=1) * 1000, np.rad2deg(np.linalg.norm(e[:, 3:], axis=1))


def bounded(q):
    q = q.copy()
    q[:, [0, 4]] = (q[:, [0, 4]] + np.pi) % (2 * np.pi) - np.pi
    return np.clip(q, LOW, HIGH)


def refine(target, start, steps=2, tool=TCP, damping=0.003):
    """Projected damped least squares. Reject steps that increase the weighted error."""
    target = batch(target, 12)
    q = bounded(batch(start, 5))
    if len(q) != len(target) or steps < 0 or damping <= 0:
        raise ValueError("Check batch size, iteration count and damping")
    scale = np.array([1, 1, 1, RADIUS, RADIUS, RADIUS])
    for _ in range(steps):
        pose, j = forward(q, tool, jacobian=True)
        e = residual(target, pose) * scale
        j *= scale[None, :, None]
        jt = j.transpose(0, 2, 1)
        step = np.linalg.solve(jt @ j + damping**2 * np.eye(5), jt @ e[:, :, None])[:, :, 0]
        proposal = bounded(q + np.clip(step, -0.5, 0.5))
        after = residual(target, forward(proposal, tool)) * scale
        better = (after**2).sum(1) < (e**2).sum(1)
        q[better] = proposal[better]
    return q


def sample(count, seed):
    return np.random.default_rng(seed).uniform(LOW, HIGH, (count, 5))
