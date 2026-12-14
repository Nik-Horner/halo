"""Simulated Cartesian suction gantry with rigid parts and onboard camera rendering."""

from contextlib import contextmanager
from math import radians

import cv2
import mujoco
import numpy as np
from kitting_vision import dictionary

HOME_Z = 0.24
PARK = (0.58, -0.015, 0.24)
PART_Z = 0.008
PICK_Z = 0.020
LIFT_Z = 0.16
TAG_SIDE = 0.072
HEAD_SITE = "cup"


def xy(pixel):
    return pixel[0] / 1000 - 0.5, 0.325 - pixel[1] / 1000


def printed_tag(tag, z):
    tag_frame = cv2.aruco.generateImageMarker(dictionary(), tag, 6)
    pieces = [
        f'<geom type="box" pos="0 0 {z}" size=".045 .045 .00012" rgba="1 1 1 1" contype="0" conaffinity="0" mass="0"/>'
    ]
    cell = TAG_SIDE / 6
    for row, col in np.argwhere(tag_frame == 0):
        x = (col - 2.5) * cell
        y = (2.5 - row) * cell
        pieces.append(
            f'<geom type="box" pos="{x} {y} {z + 0.00022}" size="{cell / 2} {cell / 2} .00012" '
            'rgba=".008 .008 .008 1" contype="0" conaffinity="0" mass="0"/>'
        )
    return "".join(pieces)


class Gantry:
    def __init__(self, layout, *, preview_size=None, preview_stride=17):
        self.layout = layout
        self.feed = {}
        self.centers = {name: xy(item["center"]) for name, item in layout["slots"].items()}
        pieces = []
        welds = []
        self.ids = {part: int(tag) for tag, part in layout["parts"].items()}
        for index, part in enumerate(sorted(self.ids)):
            x, y = 0.72 + 0.19 * (index % 2), -0.4 + 0.195 * (index // 2)
            self.feed[part] = (x, y)
            tag = self.ids[part]
            pieces.append(
                f'<body name="part_{tag}" pos="{x} {y} {PART_Z}"><freejoint/>'
                f'<geom name="block_{tag}" type="box" size=".059 .059 {PART_Z}" mass=".09" rgba=".98 .98 .96 1"/>'
                f"{printed_tag(tag, PART_Z + 0.0002)}</body>"
            )
            welds.append(
                f'<weld name="vacuum_{tag}" body1="head" body2="part_{tag}" active="false" '
                f'relpose="0 0 {PART_Z - PICK_Z} 1 0 0 0" solref=".015 1"/>'
            )
        markers = []
        for tag, quad in layout["anchors"].items():
            center = np.mean(quad, axis=0) + 0.5
            x, y = xy(center)
            markers.append(f'<body pos="{x} {y} 0">{printed_tag(int(tag), 0.0005)}</body>')
        for slot, (x, y) in self.centers.items():
            tag = layout["slots"][slot]["empty_tag"]
            markers.append(f'<body pos="{x} {y} 0">{printed_tag(tag, 0.0005)}</body>')
        self.model = mujoco.MjModel.from_xml_string(f'''
<mujoco model="tagged kitting cell">
  <compiler angle="radian"/>
  <option timestep=".002" integrator="implicitfast"/>
  <visual><global offwidth="1120" offheight="768"/><quality shadowsize="0"/></visual>
  <default><geom friction="1.2 .02 .001" solref=".008 1"/><joint damping="2"/></default>
  <worldbody>
    <light pos="0 0 2" dir="0 0 -1" diffuse=".82 .82 .82" specular="0 0 0" castshadow="false"/>
    <light pos="1 -.5 1.5" dir="-.4 .25 -1" diffuse=".32 .32 .32" specular="0 0 0" castshadow="false"/>
    <geom type="plane" size="2 2 .02" rgba=".44 .48 .46 1"/>
    <geom type="box" pos="0 0 -.012" size=".51 .335 .012" contype="0" conaffinity="0" rgba=".62 .67 .64 1"/>
    <camera name="inspection" pos="0 0 1.10" xyaxes="1 0 0 0 1 0" fovy="43"/>
    <camera name="overview" pos=".30 -.42 1.72" xyaxes="1 0 0 0 .96 .27" fovy="44"/>
    {"".join(markers)}{"".join(pieces)}
    <body name="head" pos="0 0 {HOME_Z}" gravcomp="1">
      <joint name="x" type="slide" axis="1 0 0" range="-1.2 1.2" armature=".03"/>
      <joint name="y" type="slide" axis="0 1 0" range="-.8 .8" armature=".03"/>
      <joint name="z" type="slide" axis="0 0 1" range="-.235 .3" armature=".03"/>
      <joint name="yaw" type="hinge" axis="0 0 1" range="-3.14 3.14" armature=".03"/>
      <geom name="{HEAD_SITE}" type="cylinder" size=".024 .005" rgba=".1 .21 .28 1" mass=".07"/>
      <geom type="cylinder" pos="0 0 .04" size=".015 .036" rgba=".4 .45 .49 1" mass=".18"/>
      <geom type="box" pos="0 0 .081" size=".046 .043 .009" rgba=".19 .27 .31 1" mass=".29"/>
    </body>
  </worldbody>
  <equality>{"".join(welds)}</equality>
  <actuator>
    <position joint="x" kp="700" kv="45"/>
    <position joint="y" kp="700" kv="45"/>
    <position joint="z" kp="900" kv="48"/>
    <position joint="yaw" kp="160" kv="10"/>
  </actuator>
</mujoco>''')
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=768, width=1120)
        self.preview = None
        self.preview_size = preview_size
        self.preview_stride = preview_stride
        self.cup = self.model.geom(HEAD_SITE).id
        self.move(*PARK)

    def close(self):
        if self.preview is not None:
            self.preview.close()
        self.renderer.close()

    def move(self, x, y, z, yaw=0, steps=170, record=None):
        self.data.ctrl[:] = (x, y, z - HOME_Z, yaw)
        if record is None:
            mujoco.mj_step(self.model, self.data, nstep=steps)
            return
        for offset in range(0, steps, self.preview_stride):
            mujoco.mj_step(self.model, self.data, nstep=min(self.preview_stride, steps - offset))
            record(self.pixels("overview", preview=True))

    def pixels(self, camera="inspection", *, preview=False):
        renderer = self.renderer
        if preview and self.preview_size is not None:
            if self.preview is None:
                width, height = self.preview_size
                self.preview = mujoco.Renderer(self.model, height=height, width=width)
            renderer = self.preview
        renderer.update_scene(self.data, camera=camera)
        return renderer.render().copy()

    def shift_camera(self, offset=(0.045, 0.032)):
        index = self.model.camera("inspection").id
        self.model.cam_pos[index, :2] += offset
        mujoco.mj_forward(self.model, self.data)

    @contextmanager
    def hidden_marker(self, part):
        tag = self.ids[part]
        body = self.model.body(f"part_{tag}").id
        mask = self.model.geom_bodyid == body
        colors = self.model.geom_rgba[mask].copy()
        self.model.geom_rgba[mask] = (0.98, 0.98, 0.97, 1)
        try:
            yield
        finally:
            self.model.geom_rgba[mask] = colors

    def place(self, action, capture=None, record=None):
        slot, part, sign = action
        tag = self.ids[part]
        geom = self.model.geom(f"block_{tag}").id
        weld = self.model.equality(f"vacuum_{tag}").id
        x, y = self.feed[part]
        start = float(self.data.time)
        self.move(x, y, LIFT_Z, record=record)
        self.move(x, y, PICK_Z - 0.001, record=record)
        touching = any(
            {int(contact.geom1), int(contact.geom2)} == {self.cup, geom}
            for contact in self.data.contact[: self.data.ncon]
        )
        if not touching:
            raise RuntimeError(f"The suction cup did not contact {part}.")
        self.data.eq_active[weld] = True
        self.move(x, y, LIFT_Z, record=record)
        if capture:
            capture("lifted", self.pixels("overview"))
        tx, ty = self.centers[slot]
        yaw = radians(-45 if sign == "+" else 45)
        self.move(tx, ty, LIFT_Z, yaw, record=record)
        self.move(tx, ty, PICK_Z + 0.004, yaw, record=record)
        if capture:
            capture("over socket", self.pixels("overview"))
        self.data.eq_active[weld] = False
        self.move(tx, ty, LIFT_Z, yaw, record=record)
        self.move(*PARK, record=record)
        if capture:
            capture("released", self.pixels("overview"))
        return {
            "socket": slot,
            "part": part,
            "angle": sign,
            "cup_contact": touching,
            "physics_seconds": round(float(self.data.time) - start, 3),
        }
