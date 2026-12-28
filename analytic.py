"""Closed-form inverse for the particular Z-Y-Y-Y-Z chain in arm.py."""

import numpy as np

from arm import BIAS, HIGH, LOW, OFFSETS, TCP, batch, errors, forward


def inverse(target, tool=TCP):
    """Return one in-limit solution (NaN if absent) and the number of valid branches.

    The count includes coincident branches at singularities. Geometric reachability
    only, without self-collision or path constraints.
    """
    target = batch(target, 12)
    p = target[:, :3] - OFFSETS[0]
    r = target[:, 3:].reshape(-1, 3, 3).transpose(0, 2, 1)
    if (
        not np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-6)
        or (np.linalg.det(r) < 0).any()
    ):
        raise ValueError("Expected proper rotations")
    # In the base-yaw frame every pitch joint keeps the same lateral offset.
    lateral = OFFSETS[1:, 1].sum()
    radial_sq = p[:, 0] ** 2 + p[:, 1] ** 2 - lateral**2
    l1, l2 = OFFSETS[2:4, 2]
    dx, _, dz = OFFSETS[4]
    dz += tool
    phi = np.arctan2(p[:, 1], p[:, 0])
    valid_count = np.zeros(len(p), dtype=int)
    best = np.full((len(p), 5), np.nan)
    cost = np.full(len(p), np.inf)
    for side in [1, -1]:
        radius = side * np.sqrt(np.maximum(0, radial_sq))
        yaw = phi - np.arctan2(lateral, radius)
        s, c = np.sin(yaw), np.cos(yaw)
        pitch = np.arctan2(c * r[:, 0, 2] + s * r[:, 1, 2], r[:, 2, 2])
        wrist = np.arctan2(-s * r[:, 0, 0] + c * r[:, 1, 0], -s * r[:, 0, 1] + c * r[:, 1, 1])
        # Strip off the wrist and solve the two-link triangle in the XZ plane.
        x = radius - dx * np.cos(pitch) - dz * np.sin(pitch)
        z = p[:, 2] - OFFSETS[1, 2] + dx * np.sin(pitch) - dz * np.cos(pitch)
        cosine = (x * x + z * z - l1 * l1 - l2 * l2) / (2 * l1 * l2)
        for branch in [1, -1]:
            elbow = branch * np.arccos(np.clip(cosine, -1, 1))
            shoulder = np.arctan2(x, z) - np.arctan2(l2 * np.sin(elbow), l1 + l2 * np.cos(elbow))
            angles = np.column_stack([yaw, shoulder, elbow, pitch - shoulder - elbow, wrist]) - BIAS
            dist = (angles - (HIGH + LOW) / 2 + np.pi) % (2 * np.pi) - np.pi
            q = dist + (HIGH + LOW) / 2
            valid = (
                (radial_sq >= -1e-12)
                & (abs(cosine) <= 1 + 1e-10)
                & (q >= LOW - 1e-9).all(1)
                & (q <= HIGH + 1e-9).all(1)
            )
            q = np.clip(q, LOW, HIGH)
            # A five-axis arm cannot realize every position/rotation combination.
            d, a = errors(target, forward(q, tool))
            valid &= (d <= 1e-5) & (a <= 1e-5)
            valid_count += valid
            score = np.linalg.norm(dist, axis=1)
            keep = valid & (score < cost)
            best[keep], cost[keep] = q[keep], score[keep]
    return best, valid_count
