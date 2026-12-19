import numpy as np

F32 = np.float32


def normalize(v):
    v = np.asarray(v, dtype=F32)
    length = np.linalg.norm(v)
    return v / length if length > 1e-8 else v


def translate(x, y, z):
    m = np.identity(4, dtype=F32)
    m[:3, 3] = (x, y, z)
    return m


def scale(x, y, z):
    return np.diag([x, y, z, 1.0]).astype(F32)


def rotate_x(angle):
    c, s = np.cos(angle), np.sin(angle)
    m = np.identity(4, dtype=F32)
    m[1, 1], m[1, 2] = c, -s
    m[2, 1], m[2, 2] = s, c
    return m


def rotate_y(angle):
    c, s = np.cos(angle), np.sin(angle)
    m = np.identity(4, dtype=F32)
    m[0, 0], m[0, 2] = c, s
    m[2, 0], m[2, 2] = -s, c
    return m


def look_at(eye, target, up):
    eye = np.asarray(eye, dtype=F32)
    forward = normalize(np.asarray(target, dtype=F32) - eye)
    right = normalize(np.cross(forward, up))
    true_up = np.cross(right, forward)

    m = np.identity(4, dtype=F32)
    m[0, :3], m[1, :3], m[2, :3] = right, true_up, -forward
    m[0, 3] = -np.dot(right, eye)
    m[1, 3] = -np.dot(true_up, eye)
    m[2, 3] = np.dot(forward, eye)
    return m


def perspective(fov_y_deg, aspect, near, far):
    f = 1.0 / np.tan(np.radians(fov_y_deg) / 2.0)
    m = np.zeros((4, 4), dtype=F32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2.0 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


def orthographic(left, right, bottom, top, near, far):
    m = np.identity(4, dtype=F32)
    m[0, 0] = 2.0 / (right - left)
    m[1, 1] = 2.0 / (top - bottom)
    m[2, 2] = -2.0 / (far - near)
    m[0, 3] = -(right + left) / (right - left)
    m[1, 3] = -(top + bottom) / (top - bottom)
    m[2, 3] = -(far + near) / (far - near)
    return m


# Rows are (a, b, c, d) with a*x + b*y + c*z + d >= 0 inside: left, right, bottom, top, near, far.
def frustum_planes(view_projection):
    m = np.asarray(view_projection, dtype=F32)
    planes = np.array([m[3] + m[0], m[3] - m[0],
                       m[3] + m[1], m[3] - m[1],
                       m[3] + m[2], m[3] - m[2]], dtype=F32)
    return planes / np.linalg.norm(planes[:, :3], axis=1, keepdims=True)


def boxes_in_frustum(planes, centers, half_extents):
    normals, offsets = planes[:, :3], planes[:, 3]
    # Distance of each box's most-inside corner to each plane; one negative distance means fully outside.
    reach = half_extents @ np.abs(normals).T
    return np.all(centers @ normals.T + offsets + reach >= 0.0, axis=1)


def rotate_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    m = np.identity(4, dtype=F32)
    m[0, 0], m[0, 1] = c, -s
    m[1, 0], m[1, 1] = s, c
    return m
