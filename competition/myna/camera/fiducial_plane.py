"""Calibrate a surveyed planar fixture from visible fiducial corners."""

import cv2
import numpy as np


def detect_markers(frame, dictionary, *, refine=True):
    options = cv2.aruco.DetectorParameters()
    if refine:
        options.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    options.minMarkerPerimeterRate = 0.02
    corners, ids, _ = cv2.aruco.ArucoDetector(dictionary, options).detectMarkers(frame)
    detected, duplicates = {}, set()
    if ids is not None:
        for number, quad in zip(ids.ravel(), corners, strict=True):
            tag = int(number)
            if tag in detected:
                duplicates.add(tag)
            detected[tag] = quad.reshape(4, 2)
    return detected, duplicates


def quad_center(points):
    xy = np.asarray(points, dtype=float).reshape(4, 2)
    homogeneous = np.column_stack((xy, np.ones(4)))
    intersection = np.cross(np.cross(homogeneous[0], homogeneous[2]), np.cross(homogeneous[1], homogeneous[3]))
    if abs(intersection[2]) < 1e-12:
        raise ValueError("A marker has degenerate diagonals.")
    return (intersection[:2] / intersection[2]).astype(np.float32)


def fit_plane(observed, survey, *, duplicates=(), min_coverage, max_error_px=1.5, centers_only=False):
    tags = {tag: quad for tag, quad in observed.items() if tag in survey}
    conflicting = sorted(set(duplicates) & survey.keys())
    report = {"tags": sorted(tags), "duplicate_tags": conflicting}
    if len(tags) < 4 or conflicting:
        return None, {**report, "status": "incomplete calibration"}
    centers = np.asarray([np.asarray(survey[tag]).mean(axis=0) for tag in tags], dtype=np.float32)
    coverage = float(cv2.contourArea(cv2.convexHull(centers)))
    report["anchor_coverage"] = coverage
    if coverage < min_coverage:
        return None, {**report, "status": "insufficient anchor coverage"}
    if centers_only:
        image = np.asarray([quad_center(tags[tag]) for tag in tags])
        world = np.asarray([quad_center(survey[tag]) for tag in tags])
    else:
        image = np.concatenate(list(tags.values()))
        world = np.concatenate([survey[tag] for tag in tags])
    matrix, _ = cv2.findHomography(world, image)
    if matrix is None or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-9:
        return None, {**report, "status": "degenerate calibration"}
    reprojected = cv2.perspectiveTransform(world.reshape(-1, 1, 2), matrix).reshape(-1, 2)
    maximum = float(np.linalg.norm(reprojected - image, axis=1).max())
    report["reprojection_max_px"] = maximum
    if maximum > max_error_px:
        return None, {**report, "status": "inconsistent calibration"}
    return np.linalg.inv(matrix), {**report, "status": "calibrated"}
