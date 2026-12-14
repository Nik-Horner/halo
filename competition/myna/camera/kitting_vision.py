"""Read a tagged planar kitting fixture from one bounded camera image."""

from base64 import b64decode
from binascii import Error as DecodeError
from hashlib import sha256
from math import atan2, degrees
from struct import unpack

import cv2
import numpy as np
from durable_procedure import canonical
from fiducial_plane import detect_markers, fit_plane, quad_center

PNG_HEADER = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
MAX_IMAGE_BYTES = 900_000
MAX_EDGE = 1280
TAG_COUNT = 50


def dictionary():
    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


class KittingVision:
    def __init__(self, layout):
        self.anchors = {int(tag): np.asarray(quad, dtype=np.float32) for tag, quad in layout["anchors"].items()}
        self.slots = {
            name: (item["empty_tag"], np.asarray(item["center"], dtype=np.float32))
            for name, item in layout["slots"].items()
        }
        self.parts = {int(tag): name for tag, name in layout["parts"].items()}
        self.empty_slots = {tag: slot for slot, (tag, _) in self.slots.items()}
        ids = [*self.anchors, *self.empty_slots, *self.parts]
        points = list(self.anchors.values()) + [center for _, center in self.slots.values()]
        if (
            len(self.anchors) < 4
            or len(self.slots) < 4
            or len(self.parts) != len(self.slots)
            or len(self.empty_slots) != len(self.slots)
            or len(set(ids)) != len(ids)
            or any(type(tag) is not int or not 0 <= tag < TAG_COUNT for tag in ids)
            or len(set(self.parts.values())) != len(self.parts)
            or any(quad.shape != (4, 2) for quad in self.anchors.values())
            or any(center.shape != (2,) for _, center in self.slots.values())
            or not all(np.isfinite(point).all() for point in points)
        ):
            raise ValueError("Invalid camera survey or marker assignments.")
        centers = np.array([center for _, center in self.slots.values()])
        distance = np.linalg.norm(centers[:, None] - centers[None, :], axis=-1)
        np.fill_diagonal(distance, np.inf)
        self.radius = float(distance.min()) / 5
        if self.radius <= 0:
            raise ValueError("Surveyed sockets must have distinct centers.")
        anchors = np.array([quad.mean(axis=0) for quad in self.anchors.values()])
        self.coverage = 0.8 * float(cv2.contourArea(cv2.convexHull(anchors)))
        if self.coverage <= 0:
            raise ValueError("Surveyed anchors must enclose a planar area.")
        self.digest = sha256(canonical(layout).encode()).hexdigest()

    @staticmethod
    def decode(packet):
        if not isinstance(packet, str) or len(packet) > 4 * ((MAX_IMAGE_BYTES + 2) // 3):
            raise ValueError("A bounded PNG camera frame is required.")
        try:
            raw = b64decode(packet, validate=True)
        except DecodeError as error:
            raise ValueError("The camera frame encoding is invalid.") from error
        if len(raw) < 24 or len(raw) > MAX_IMAGE_BYTES or not raw.startswith(PNG_HEADER):
            raise ValueError("A bounded PNG camera frame is required.")
        width, height = unpack(">II", raw[16:24])
        if not 0 < min(width, height) <= max(width, height) <= MAX_EDGE:
            raise ValueError("The camera frame size is unsupported.")
        try:
            frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        except cv2.error as error:
            raise ValueError("The camera frame could not be decoded.") from error
        if frame is None:
            raise ValueError("The camera frame could not be decoded.")
        return frame, sha256(raw).hexdigest()

    def observe(self, packet):
        frame, image_digest = self.decode(packet)
        _, thresholded = cv2.threshold(frame, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        markers, duplicates = detect_markers(thresholded, dictionary())
        if duplicates:
            raise ValueError("The camera sees a repeated marker identity.")
        if not self.anchors.keys() <= markers.keys():
            raise ValueError("The camera cannot see every surveyed fixture anchor.")
        plane, calibration = fit_plane(markers, self.anchors, min_coverage=self.coverage, max_error_px=2.4)
        if plane is None:
            raise ValueError(f"Fixture camera calibration failed: {calibration['status']}.")

        states = {}
        for tag, quad in markers.items():
            if tag in self.anchors:
                continue
            if tag not in self.parts and tag not in self.empty_slots:
                raise ValueError("The camera sees an unregistered fixture marker.")
            flat = cv2.perspectiveTransform(quad.reshape(1, 4, 2), plane).reshape(4, 2)
            center = quad_center(flat)
            candidates = [
                slot for slot, (_, target) in self.slots.items() if np.linalg.norm(center - target) <= self.radius
            ]
            if len(candidates) != 1:
                raise ValueError("A marker is outside every surveyed socket.")
            (slot,) = candidates
            if slot in states:
                raise ValueError(f"The camera sees conflicting occupancy evidence at socket {slot}.")
            if tag in self.empty_slots:
                if self.empty_slots[tag] != slot:
                    raise ValueError(f"The empty marker at socket {slot} does not match the survey.")
                states[slot] = "empty"
                continue
            edge = flat[1] - flat[0]
            angle = degrees(atan2(float(edge[1]), float(edge[0])))
            if min(abs(angle - 45), abs(angle + 45)) > 15:
                raise ValueError(f"Socket {slot} has an orientation outside the approved camera range.")
            states[slot] = f"{self.parts[tag]} {'+' if angle > 0 else '-'}45"

        missing = sorted(self.slots.keys() - states.keys())
        if missing:
            raise ValueError(f"No positive occupancy evidence at sockets {', '.join(missing)}.")
        evidence = {
            "layout_sha256": self.digest,
            "image_sha256": image_digest,
            "anchor_count": len(calibration["tags"]),
            "reprojection_max_px": round(calibration["reprojection_max_px"], 3),
        }
        return states, evidence
