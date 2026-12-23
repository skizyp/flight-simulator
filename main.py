# Flight simulator for kids. Run: python main.py
import asyncio, cmath, math, os, random, sys
from types import SimpleNamespace
import pygame

W, H, VIEW_H = 1200, 760, 600
DT = 1 / 120


KNOTS, FEET, FPM, LB = 1.94384, 3.28084, 196.850, 0.224809


def smooth(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


VNE = 220


class Warnings:
    NAMES = ("stall", "overspeed", "sink_rate", "altitude")

    def __init__(self):
        self.sounds, self.wait, self.last_h = {}, 0.0, 0.0
        if not pygame.mixer.get_init():
            return
        folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sounds")
        for name in self.NAMES:
            for ext in (".wav", ".ogg", ".mp3"):
                path = os.path.join(folder, name + ext)
                if os.path.exists(path):
                    self.sounds[name] = pygame.mixer.Sound(path)
                    break

    def update(self, p, dt):
        self.wait -= dt
        ft, last, self.last_h = p.h * FEET, self.last_h, p.h * FEET
        flying = p.h > 1 and p.crash_timer <= 0
        name = None
        if flying and p.sep > 0.2:
            name = "stall"
        elif flying and p.V * KNOTS > VNE:
            name = "overspeed"
        elif flying and ft < 500 and p.vy * FPM < -1500:
            name = "sink_rate"
        elif flying and last > 500 >= ft:
            name, self.wait = "altitude", 0.0
        if name and self.wait <= 0 and name in self.sounds:
            self.sounds[name].play()
            self.wait = 2.0


# Flight physics
class Aircraft:
    MASS, G, AREA, ASPECT = 1600.0, 9.81, 13.5, 10.0
    MAX_THRUST = 5500.0
    MAX_RATE = 25.0

    def __init__(self):
        self.reset()

    def reset(self):
        self.req_aoa, self.throttle = 3.0, 0.0
        self.x, self.h = 0.0, 0.0
        self.vx, self.vy = 0.0, 0.0
        self.aoa, self.sep = 3.0, 0.0
        self.nose, self.q = math.radians(3), 0.0
        self.crash_timer, self.on_ground = 0.0, False
        self.forces()

    def forces(self):
        a = math.radians(self.aoa)
        self.V = math.hypot(self.vx, self.vy)
        self.gamma = math.atan2(self.vy, self.vx) if self.V > 0.5 else 0.0
        self.rho = 1.225 * (1 - 2.25577e-5 * self.h) ** 4.2559
        cl_att = 0.10 + 0.085 * self.aoa
        cd_att = 0.025 + cl_att ** 2 / (math.pi * 0.8 * self.ASPECT)
        cl_st = math.sin(2 * a)
        cd_st = 0.18 + 2 * math.sin(a) ** 2
        s = self.sep
        self.cl = (1 - s) * cl_att + s * cl_st
        self.cd = (1 - s) * cd_att + s * cd_st
        q = 0.5 * self.rho * self.V ** 2
        # lift and drag formulas
        self.lift = q * self.AREA * self.cl
        self.drag = q * self.AREA * self.cd
        self.weight = self.MASS * self.G
        self.thrust = self.throttle * self.MAX_THRUST
        self.pitch = self.nose

    def step(self, dt):
        if self.crash_timer > 0:
            self.crash_timer -= dt
            if self.crash_timer <= 0:
                self.reset()
            return
        limit = math.radians(self.MAX_RATE)
        target = self.req_aoa
        if self.req_aoa == 3.0 and self.h > 0 and self.V > 15:
            steady = math.asin(max(-0.5, min(0.5, (self.thrust - self.drag) / self.weight)))
            nudge = 0.4 * math.degrees(self.gamma - steady)
            target -= max(-4.0, min(4.0, nudge))
            target = min(target, max(self.req_aoa, 13.0))
        # nose turns slowly towards the joystick angle
        self.q += (8.0 * math.radians(target - self.aoa) - 4.5 * self.q) * dt
        self.q = max(-limit, min(limit, self.q))
        self.nose += self.q * dt
        flight_path = math.atan2(self.vy, self.vx) if math.hypot(self.vx, self.vy) > 0.5 else 0.0
        self.aoa = math.degrees(math.remainder(self.nose - flight_path, math.tau))
        target = smooth((self.aoa - 14) / 8) if self.aoa > 0 else smooth((-self.aoa - 11) / 7)
        self.sep += (target - self.sep) * dt / 0.3
        self.forces()
        cg, sg = math.cos(self.gamma), math.sin(self.gamma)
        fx = self.thrust * math.cos(self.pitch) - self.drag * cg - self.lift * sg
        fy = (self.thrust * math.sin(self.pitch) - self.drag * sg
              + self.lift * cg - self.weight)
        self.on_ground = self.h <= 0 and fy <= 0
        if self.on_ground:
            if self.vx > 0:
                fx -= 0.03 * -fy
            self.vx = max(0.0, self.vx + fx / self.MASS * dt)
            self.vy = 0.0
        else:
            self.vx += fx / self.MASS * dt
            self.vy += fy / self.MASS * dt
        self.x += self.vx * dt
        self.h += self.vy * dt
        if self.h < 0:
            if self.vy < -8 or self.pitch < math.radians(-6):
                self.crash_timer = 3.0
                self.h = self.vx = self.vy = self.sep = 0.0
                self.forces()
                self.thrust = 0.0
                return
            self.h, self.vy = 0.0, 0.0


# Air moving around the plane
class Airflow:
    MU = complex(-0.08, 0.05)
    R = abs(1 - MU)

    def __init__(self):
        self.air = []

    def airfoil(self):
        pts = []
        for i in range(60):
            z = self.MU + self.R * cmath.exp(1j * math.tau * i / 60)
            pts.append(z + 1 / z)
        return pts

    def velocity(self, z, a, circ):
        root = cmath.sqrt(z - 2) * cmath.sqrt(z + 2)
        zeta = max((z + root) / 2, (z - root) / 2, key=lambda q: abs(q - self.MU))
        d = zeta - self.MU
        w = (cmath.exp(-1j * a) - self.R ** 2 * cmath.exp(1j * a) / d ** 2
             + 1j * circ / (math.tau * d))
        jac = 1 - 1 / zeta ** 2
        v = (w / (jac if abs(jac) > 0.12 else 0.12)).conjugate()
        for pos, strength in ((-3.0, 1.1), (3.2, -1.1)):
            r = z - pos
            v += strength / math.tau * r / max(abs(r) ** 2, 0.15)
        return v / max(1.0, abs(v) / 2.5)

    def shear_height(self, X, aoa, sep):
        start = 2.0 - 3.6 * sep
        if sep < 0.05 or not start < X < 9:
            return 0.0
        return 0.25 + (X - start) * sep * math.tan(math.radians(min(abs(aoa), 40))) * 0.9

    def step(self, p, dt, level):
        d = -cmath.exp(1j * p.gamma)
        turn = cmath.exp(1j * p.pitch)
        a = math.radians(p.aoa)
        circ, side, free = 2.0 * p.cl, 1 if p.aoa >= 0 else -1, cmath.exp(1j * a)
        if not self.air:
            self.air = [[complex(random.uniform(-14, 14), random.uniform(-7, 7))] for _ in range(600)]
        move = p.V * 0.09 * dt
        for trail in self.air:
            w = trail[-1]
            for _ in range(2):
                v = d
                near = smooth((8 - abs(w)) / 5)
                if near:
                    z = (-w / turn).conjugate()
                    top = self.shear_height(z.real, p.aoa, p.sep)
                    if top and -0.1 < z.imag * side < top:
                        v = 0.3 * d + complex(random.gauss(0, 1), random.gauss(0, 1))
                    else:
                        v -= near * turn * (self.velocity(z, a, circ) - free).conjugate()
                w += v * move / 2
            trail.append(w)
            del trail[:-18]
            if abs(w.real) > 14:
                trail[:] = [complex(w.real - math.copysign(28, w.real), random.uniform(-7.5, 7.5))]
            elif abs(w.imag) > 7.5:
                trail[:] = [complex(random.uniform(-14, 14), w.imag - math.copysign(15, w.imag))]


INK, WHITE, RED = (35, 45, 70), (255, 255, 255), (225, 60, 60)
# Drawing
class Renderer:
    def __init__(self, screen):
        self.screen = screen
        self.font = pygame.font.SysFont("arial", 15)
        self.bold = pygame.font.SysFont("arial", 19, bold=True)
        self.clock_t = 0.0
        self.flow = Airflow()
        random.seed(3)
        self.clouds = [(i % 5 * 320 + random.uniform(0, 150), i // 5 * 320 + random.uniform(0, 150),
                        random.uniform(0.6, 1.2)) for i in range(25)]

    def text(self, s, pos, font=None, color=INK, center=False):
        img = (font or self.font).render(s, True, color)
        rect = img.get_rect(center=pos) if center else img.get_rect(topleft=pos)
        self.screen.blit(img, rect)

    def to_screen(self, z, pitch):
        c, s = math.cos(pitch), math.sin(pitch)
        X, Y = z.real * 45, z.imag * 45
        return (W / 2 - X * c - Y * s, VIEW_H / 2 + X * s - Y * c)

    def background(self, p):
        self.screen.fill((125, 200, 245))
        c, n = 1.0, 0.0

        def at(x, y):
            return (W / 2 + x * c + y * n, VIEW_H / 2 + x * n - y * c)

        pygame.draw.circle(self.screen, (255, 225, 80), at(-480, 215), 42)
        for cx, cy, k in self.clouds:
            x = (cx - p.x * 3 * k) % 1600 - 800
            y = (cy - p.h * 3 * k) % 1600 - 800
            for dx, dy, r in ((-25, 4, 26), (8, 20, 34), (45, 26, 36), (80, 12, 30), (108, 3, 23)):
                pygame.draw.circle(self.screen, (240, 250, 255), at(x + dx * k, y + dy * k), int(r * k))
            pygame.draw.polygon(self.screen, (240, 250, 255), [
                at(x - 30 * k, y + 8 * k), at(x + 115 * k, y + 8 * k),
                at(x + 115 * k, y - 20 * k), at(x - 30 * k, y - 20 * k)])
        drop = 45 + p.h * 4
        if drop < 900:
            pygame.draw.polygon(self.screen, (95, 185, 85), [
                at(-1400, -drop), at(1400, -drop), at(1400, -drop - 1500), at(-1400, -drop - 1500)])
            for i in range(28):
                x = (i * 100 - p.x * 4) % 2800 - 1400
                pygame.draw.line(self.screen, WHITE, at(x, -drop - 15), at(x + 45, -drop - 15), 6)

    def airflow(self, p, dt):
        if p.V < 3:
            return
        self.flow.step(p, dt, -(45 + p.h * 4) / 45)
        for trail in self.flow.air:
            if len(trail) < 2:
                continue
            if trail[-1].imag < -(45 + p.h * 4) / 45:
                continue
            pts = [(W / 2 + w.real * 45, VIEW_H / 2 - w.imag * 45) for w in trail]
            pygame.draw.lines(self.screen, (215, 240, 255), False, pts, 2)
            pygame.draw.line(self.screen, WHITE, pts[-min(5, len(pts))], pts[-1], 3)

    def eddies(self, p):
        if p.sep < 0.1 or p.V < 3:
            return
        side = 1 if p.aoa >= 0 else -1
        start = 2.0 - 3.6 * p.sep
        for i in range(8):
            X = start + 0.3 + (i * 0.65 + self.clock_t * 0.7) % (5.6 - start)
            top = self.flow.shear_height(X, p.aoa, p.sep)
            if not top:
                continue
            r = 0.12 + top * 0.25
            centre = complex(X, side * (0.1 + top * 0.5))
            spin = -side * self.clock_t * 5 + i
            pts = [self.to_screen(centre + cmath.rect(r * (0.4 + j / 20), spin - side * j * 0.4),
                                  p.pitch) for j in range(13)]
            pygame.draw.lines(self.screen, (245, 110, 90), False, pts, 3)

    def plane(self, p):
        def poly(coords, color):
            pts = [self.to_screen(complex(*c), p.pitch) for c in coords]
            pygame.draw.polygon(self.screen, color, pts)
            pygame.draw.polygon(self.screen, INK, pts, 3)
        poly([(2.4, 0.3), (3.3, 1.6), (3.9, 1.6), (3.8, 0.1)], (250, 180, 40))
        poly([(-3.3, 0), (-3, 0.5), (-2, 0.65), (-0.5, 0.65), (3.8, 0.2),
              (3.8, -0.05), (0.5, -0.6), (-2.5, -0.55), (-3.1, -0.35)], (235, 75, 70))
        poly([(-2, 0.55), (-1.3, 1.05), (-0.3, 1.0), (0.2, 0.55)], (190, 235, 255))
        poly([(3.0, 0.1), (3.9, 0.2), (4.1, 0.0), (3.1, -0.05)], (250, 180, 40))
        poly([(z.real, z.imag) for z in self.flow.airfoil()], (255, 210, 60))
        for x in (-2.3, 0.3):
            pygame.draw.circle(self.screen, INK, self.to_screen(complex(x, -0.85), p.pitch), 11)
        blade = 0.9 * math.sin(self.clock_t * (8 + 40 * p.throttle))
        pygame.draw.line(self.screen, INK, self.to_screen(complex(-3.4, blade), p.pitch),
                         self.to_screen(complex(-3.4, -blade), p.pitch), 7)

    def arrow(self, angle, force, color, name):
        ux, uy = math.cos(angle), -math.sin(angle)
        if force < 0:
            ux, uy, force = -ux, -uy, -force
        length = min(force / 55, 195)
        start = (W / 2, VIEW_H / 2)
        end = (start[0] + ux * length, start[1] + uy * length)
        if length > 2:
            pygame.draw.line(self.screen, color, start, end, 9)
            head = min(18, length)
            pygame.draw.polygon(self.screen, color, [
                (end[0] + ux * head, end[1] + uy * head),
                (end[0] - uy * head * .7, end[1] + ux * head * .7),
                (end[0] + uy * head * .7, end[1] - ux * head * .7)])
        label = self.bold.render(f"{name} {force * LB:,.0f} lb", True, color, WHITE)
        self.screen.blit(label, label.get_rect(center=(end[0] + ux * 75, end[1] + uy * 30)))

    def slider(self, rect, frac, label):
        self.text(label, (rect.x, rect.y - 30), self.bold)
        pygame.draw.rect(self.screen, (180, 195, 215), rect, border_radius=6)
        x = rect.x + frac * rect.w
        pygame.draw.rect(self.screen, (80, 140, 230), (rect.x, rect.y, x - rect.x, rect.h), border_radius=6)
        pygame.draw.circle(self.screen, (250, 150, 40), (x, rect.centery), 14)

    def joystick(self, rect, req):
        self.text(f"Requested angle of attack: {req:+.1f}°", (340, 640), self.bold)
        cx, cy = rect.center
        pygame.draw.circle(self.screen, (180, 195, 215), (cx, cy), rect.w // 2)
        pygame.draw.circle(self.screen, INK, (cx, cy), rect.w // 2, 3)
        u = (req - 3) / 17 if req >= 3 else (req - 3) / 13
        y = cy - 46 * math.copysign(abs(u) ** (1 / 1.5), u)
        pygame.draw.line(self.screen, INK, (cx, cy), (cx, y), 8)
        pygame.draw.circle(self.screen, (250, 150, 40), (cx, y), 22)
        pygame.draw.circle(self.screen, INK, (cx, y), 22, 3)
        self.text("Nose UP", (cx + 75, cy - 50), self.bold)
        self.text("Nose DOWN", (cx + 75, cy + 30), self.bold)

    def draw(self, p, sliders, dt):
        self.clock_t += dt * p.V / 50 * 3
        self.screen.set_clip((0, 0, W, VIEW_H))
        self.background(p)
        self.airflow(p, dt)
        self.plane(p)
        self.eddies(p)
        g = p.gamma
        self.arrow(g + math.pi / 2, p.lift, (40, 150, 70), "Lift")
        self.arrow(-math.pi / 2, p.weight, (130, 70, 180), "Gravity")
        self.arrow(p.pitch, p.thrust, (220, 110, 0), "Thrust")
        self.arrow(g + math.pi, p.drag, RED, "Drag")
        info = (f"Airspeed {p.V * KNOTS:.0f} kt    Altitude {p.h * FEET:,.0f} ft    "
                f"Vertical speed {p.vy * FPM:+,.0f} ft/min    Pitch {math.degrees(p.pitch):+.0f}°")
        self.text(info, (W / 2, 20), self.bold, center=True)
        if p.crash_timer > 0:
            self.text("Bump! Too hard a landing. Starting again...", (W / 2, 70), self.bold, RED, True)
        elif p.sep > 0.3:
            self.text("STALL! Airflow separated: lower the angle.",
                      (250, 60), self.bold, RED, True)
        if p.V * KNOTS > VNE:
            self.text("OVERSPEED! Raise the nose or reduce thrust.", (W - 250, 60), self.bold, RED, True)
        self.screen.set_clip(None)
        pygame.draw.rect(self.screen, (245, 248, 255), (0, VIEW_H, W, H - VIEW_H))
        aoa_bar, thr_bar = sliders
        self.joystick(aoa_bar, p.req_aoa)
        self.text(f"Actual angle of attack: {p.aoa:+.1f}°  (stall near 16°)", (340, 680), self.bold)
        self.slider(thr_bar, p.throttle, f"Engine thrust: {p.thrust * LB:,.0f} lb ({p.throttle:.0%})")


TOPICS = {
    "Welcome": "Four forces act on a flying plane. Click an arrow to learn about it, or use the buttons on the left. This plane is only an example, so it stays still.",
    "Lift": "Lift is the upward push from the wings. The wings turn air downwards, with lower pressure above than below. Faster air or a bigger angle of attack (before the stall) gives more lift. Lift acts at right angles to the oncoming air.",
    "Gravity": "Gravity pulls the plane towards the ground. This pull is called weight. Our plane has a mass of 1,600 kg, so it weighs about 3,500 lb, and that does not change while you fly.",
    "Thrust": "Thrust is the forward force. The engine spins the propeller, which pushes air backwards, so the air pushes the plane forwards. More thrust than drag lets the plane speed up or climb.",
    "Drag": "Drag is the air resisting the plane. At the same angle, twice the speed gives four times the drag. A big angle of attack adds much more drag. In steady level flight, drag balances thrust and lift balances gravity.",
    "Angle of attack": "This is the angle between the wing and the oncoming air. Watch the plane tilt: the air is pushed aside differently. A bigger angle gives more lift, but only up to a point. It is not the same as the angle to the ground.",
    "Stall": "Above about 16 degrees the air cannot follow the top of the wing. It breaks away and swirls. Lift drops and drag grows. To recover, lower the nose to reduce the angle of attack. A stall is not the engine stopping.",
    "How to fly": "Push thrust to full. At about 90 knots push the joystick up a little to take off, then bring it back to the middle. More thrust climbs, less thrust comes down. Land gently. The guide button brings you back here.",
}
ARROWS = {"Lift": (0, -178, (40, 150, 70)), "Gravity": (0, 190, (130, 70, 180)),
          "Thrust": (210, 0, (220, 110, 0)), "Drag": (-210, 0, RED)}


# The start page
class Guide:
    START = pygame.Rect(960, 30, 210, 60)

    def __init__(self, view):
        self.view, self.topic = view, "Welcome"
        names = ("Angle of attack", "Stall", "How to fly")
        self.buttons = {n: pygame.Rect(25, 390 + 60 * i, 190, 46) for i, n in enumerate(names)}
        self.demo = SimpleNamespace(V=45, gamma=0.0, pitch=0.05, aoa=3.0, cl=0.36,
                                    sep=0.0, h=600, x=0.0, throttle=0.3)

    def click(self, pos):
        if self.START.collidepoint(pos):
            return True
        for name, rect in self.buttons.items():
            if rect.collidepoint(pos):
                self.topic = name
        x, y = pos[0] - W / 2, pos[1] - VIEW_H / 2
        for name, (dx, dy, _) in ARROWS.items():
            length = math.hypot(dx, dy)
            along = (x * dx + y * dy) / length
            if 30 < along < length + 70 and abs(x * dy - y * dx) / length < 35:
                self.topic = name
        return False

    def button(self, rect, label, color):
        pygame.draw.rect(self.view.screen, color, rect, border_radius=12)
        pygame.draw.rect(self.view.screen, INK, rect, 3, border_radius=12)
        self.view.text(label, rect.center, self.view.bold, center=True)

    def draw(self, dt):
        v, d = self.view, self.demo
        v.clock_t += dt * 3
        angle = {"Stall": 21.0, "Angle of attack": 6 - 7 * math.cos(v.clock_t / 3)}.get(self.topic, 3.0)
        d.aoa, d.pitch = angle, math.radians(angle)
        d.sep = 1.0 if self.topic == "Stall" else 0.0
        d.cl = 0.8 if d.sep else 0.1 + 0.085 * angle
        d.x += dt * 10
        v.background(d)
        v.airflow(d, dt)
        v.plane(d)
        v.eddies(d)
        for name, (dx, dy, color) in ARROWS.items():
            length = math.hypot(dx, dy)
            ux, uy = dx / length, dy / length
            end = (W / 2 + dx, VIEW_H / 2 + dy)
            width = 16 if name == self.topic else 9
            pygame.draw.line(v.screen, color, (W / 2, VIEW_H / 2), end, width)
            pygame.draw.polygon(v.screen, color, [
                (end[0] + ux * 26, end[1] + uy * 26), (end[0] - uy * 18, end[1] + ux * 18),
                (end[0] + uy * 18, end[1] - ux * 18)])
            label = v.bold.render(name, True, color, WHITE)
            v.screen.blit(label, label.get_rect(center=(end[0] + ux * 65, end[1] + uy * 42)))
        v.text("How does a plane fly?", (W / 2, 30), v.bold, center=True)
        v.text("Click an arrow!  (Arrow sizes here are just an example.)", (W / 2, 56), center=True)
        for name, rect in self.buttons.items():
            self.button(rect, name, (255, 225, 120) if name == self.topic else WHITE)
        self.button(self.START, "START FLYING", (130, 220, 120))
        pygame.draw.rect(v.screen, (245, 248, 255), (0, VIEW_H, W, H - VIEW_H))
        v.text(self.topic, (40, VIEW_H + 15), v.bold)
        line, y = "", VIEW_H + 50
        for word in TOPICS[self.topic].split():
            if v.bold.size(line + word)[0] > W - 80:
                v.text(line, (40, y), v.bold)
                line, y = "", y + 28
            line += word + " "
        v.text(line, (40, y), v.bold)


async def main():
    pygame.mixer.pre_init(44100, -16, 1)
    pygame.init()
    alarms = Warnings()
    screen = pygame.display.set_mode((W, H), 0 if sys.platform == "emscripten" else pygame.SCALED | pygame.RESIZABLE)
    pygame.display.set_caption("How does a plane fly?")
    plane, view, clock = Aircraft(), Renderer(screen), pygame.time.Clock()
    sliders = [pygame.Rect(52, 612, 136, 136), pygame.Rect(810, 690, 350, 12)]
    active, accumulator = None, 0.0
    guide, in_guide = Guide(view), True
    guide_button = pygame.Rect(W - 130, 40, 110, 38)
    while True:
        frame = min(clock.tick(60) / 1000, 0.1)
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                pygame.quit()
                return
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                if in_guide:
                    in_guide = not guide.click(e.pos)
                    continue
                if guide_button.collidepoint(e.pos):
                    in_guide, active = True, None
                    continue
                active = next((i for i, r in enumerate(sliders)
                               if r.inflate(30, 30).collidepoint(e.pos)), None)
            if e.type == pygame.MOUSEBUTTONUP:
                active = None
        if active is not None:
            r = sliders[active]
            frac = max(0.0, min(1.0, (pygame.mouse.get_pos()[0] - r.x) / r.w))
            if active == 0:
                u = max(-1.0, min(1.0, (r.centery - pygame.mouse.get_pos()[1]) / 46))
                if abs(u) < 0.15:
                    u = 0.0
                u = math.copysign(abs(u) ** 1.5, u)
                plane.req_aoa = round((3 + u * (17 if u >= 0 else 13)) * 2) / 2
            else:
                plane.throttle = frac
        if in_guide:
            guide.draw(frame)
            pygame.display.flip()
            await asyncio.sleep(0)  # lets the browser update
            continue
        accumulator += frame
        while accumulator >= DT:
            plane.step(DT)
            accumulator -= DT
        alarms.update(plane, frame)
        view.draw(plane, sliders, frame)
        guide.button(guide_button, "Guide", WHITE)
        pygame.display.flip()
        await asyncio.sleep(0)


if __name__ == "__main__":
    asyncio.run(main())
