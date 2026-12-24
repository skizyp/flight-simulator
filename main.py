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


VNE = 250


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
        elif flying and ft < 500 and p.vy * FPM < -3000:
            name = "sink_rate"
        elif flying and last > 500 >= ft:
            name, self.wait = "altitude", 0.0
        if name and self.wait <= 0 and name in self.sounds:
            self.sounds[name].play()
            self.wait = 2.0


# Flight physics
class Aircraft:
    MASS, G, AREA, ASPECT = 1000.0, 9.81, 9.0, 7.0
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
        self.gear_down, self.gear, self.crash_reason = True, 1.0, ""
        self.forces()

    def forces(self):
        a = math.radians(self.aoa)
        self.V = math.hypot(self.vx, self.vy)
        self.gamma = math.atan2(self.vy, self.vx) if self.V > 0.5 else 0.0
        self.rho = 1.225 * (1 - 2.25577e-5 * self.h) ** 4.2559
        cl_att = 0.02 + 0.085 * self.aoa
        cd_att = 0.027 + cl_att ** 2 / (math.pi * 0.8 * self.ASPECT)
        cl_st = math.sin(2 * a)
        cd_st = 0.18 + 2 * math.sin(a) ** 2
        s = self.sep
        self.cl = (1 - s) * cl_att + s * cl_st
        self.cd = (1 - s) * cd_att + s * cd_st + 0.015 * self.gear   # wheels add drag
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
        move = dt / 2                               # gear takes 2 seconds
        self.gear += max(-move, min(move, self.gear_down - self.gear))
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
            if self.vy < -16 or self.pitch < math.radians(-12) or self.gear < 0.95:
                self.crash_reason = ("You landed without the wheels down!" if self.gear < 0.95
                                     else "That landing was too hard.")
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
        move = p.V * 0.12 * dt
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


INK, WHITE, RED = (36, 40, 50), (251, 249, 244), (168, 50, 40)
CYAN, DIM, PANEL = (38, 84, 124), (196, 188, 170), (239, 234, 222)
# Drawing
class Renderer:
    def __init__(self, screen):
        self.screen = screen
        self.font = pygame.font.Font(None, 20)
        self.bold = pygame.font.Font(None, 25)
        self.clock_t = 0.0
        self.flow = Airflow()
        folder = os.path.dirname(os.path.abspath(__file__))
        self.body, self.wheel, self.prop = (
            pygame.image.load(os.path.join(folder, name + ".png")).convert_alpha()
            for name in ("plane", "wheel", "prop"))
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
        self.screen.fill(PANEL)
        for x in range(int(-p.x * 4 % 100), W, 100):
            pygame.draw.line(self.screen, (224, 218, 204), (x, 0), (x, VIEW_H))
        for y in range(int((VIEW_H / 2 + p.h * 4) % 100), VIEW_H, 100):
            pygame.draw.line(self.screen, (224, 218, 204), (0, y), (W, y))

        def at(x, y):
            return (W / 2 + x, VIEW_H / 2 - y)

        drop = 45 + p.h * 4
        if drop < 900:
            pygame.draw.polygon(self.screen, (205, 199, 182), [
                at(-1400, -drop), at(1400, -drop), at(1400, -drop - 1500), at(-1400, -drop - 1500)])
            for i in range(28):
                x = (i * 100 - p.x * 4) % 2800 - 1400
                pygame.draw.line(self.screen, CYAN, at(x, -drop - 15), at(x + 45, -drop - 15), 6)

    def airflow(self, p, dt):
        if p.V < 3:
            return
        self.flow.step(p, dt, -(45 + p.h * 4) / 45)
        floor = -(45 + p.h * 4) / 45
        for trail in self.flow.air:
            w = trail[-1]
            if w.imag >= floor:
                pygame.draw.circle(self.screen, (122, 148, 170),
                                   (int(W / 2 + w.real * 45), int(VIEW_H / 2 - w.imag * 45)), 2)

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
            pygame.draw.lines(self.screen, (168, 50, 40), False, pts, 3)

    def plane(self, p):
        for X in (-2.3, 0.3):                       # landing gear
            wheel = self.to_screen(complex(X, -0.25 - 0.65 * p.gear), p.pitch)
            top = self.to_screen(complex(X, -0.2), p.pitch)
            pygame.draw.line(self.screen, INK, top, wheel, 6)
            self.screen.blit(self.wheel, self.wheel.get_rect(center=wheel))
        self.sprite(self.body, (W / 2, VIEW_H / 2), p.pitch)
        spin = abs(math.sin(self.clock_t * (8 + 40 * p.throttle)))
        blade = pygame.transform.smoothscale(self.prop, (12, 10 + int(80 * spin)))
        self.sprite(blade, self.to_screen(complex(-3.6, 0), p.pitch), p.pitch)

    def sprite(self, image, centre, pitch):
        turned = pygame.transform.rotozoom(image, math.degrees(pitch), 1)
        self.screen.blit(turned, turned.get_rect(center=centre))

    def tag(self, words, center, color):
        img = self.bold.render(words, True, color)
        box = img.get_rect(center=center).inflate(18, 8)
        pygame.draw.rect(self.screen, WHITE, box, border_radius=4)
        pygame.draw.rect(self.screen, color, box, 2, border_radius=4)
        self.screen.blit(img, img.get_rect(center=box.center))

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
        self.tag(f"{name} {force * LB:,.0f} lb", (end[0] + ux * 75, end[1] + uy * 30), color)

    def slider(self, rect, frac, label):
        self.text(label, (rect.x, rect.y - 30), self.bold)
        pygame.draw.rect(self.screen, DIM, rect, border_radius=6)
        x = rect.x + frac * rect.w
        pygame.draw.rect(self.screen, CYAN, (rect.x, rect.y, x - rect.x, rect.h), border_radius=6)
        pygame.draw.circle(self.screen, CYAN, (x, rect.centery), 14)

    def joystick(self, rect, req):
        self.text(f"Commanded AoA: {req:+.1f}°", (340, 640), self.bold)
        cx, cy = rect.center
        pygame.draw.circle(self.screen, DIM, (cx, cy), rect.w // 2)
        pygame.draw.circle(self.screen, INK, (cx, cy), rect.w // 2, 3)
        u = (req - 3) / 17 if req >= 3 else (req - 3) / 13
        y = cy - 46 * math.copysign(abs(u) ** (1 / 1.5), u)
        pygame.draw.line(self.screen, INK, (cx, cy), (cx, y), 8)
        pygame.draw.circle(self.screen, CYAN, (cx, y), 22)
        pygame.draw.circle(self.screen, INK, (cx, y), 22, 3)
        self.text("PITCH UP", (cx + 75, cy - 50), self.bold)
        self.text("PITCH DOWN", (cx + 75, cy + 30), self.bold)

    def draw(self, p, sliders, dt):
        self.clock_t += dt * p.V / 50 * 3
        self.screen.set_clip((0, 0, W, VIEW_H))
        self.background(p)
        self.airflow(p, dt)
        self.plane(p)
        self.eddies(p)
        g = p.gamma
        self.arrow(g + math.pi / 2, p.lift, (46, 112, 74), "Lift")
        self.arrow(-math.pi / 2, p.weight, (94, 68, 128), "Weight")
        self.arrow(p.pitch, p.thrust, (176, 106, 24), "Thrust")
        self.arrow(g + math.pi, p.drag, RED, "Drag")
        info = (f"Airspeed {p.V * KNOTS:.0f} kt    Altitude {p.h * FEET:,.0f} ft    "
                f"Vertical speed {p.vy * FPM:+,.0f} ft/min    Pitch {math.degrees(p.pitch):+.0f}°")
        self.text(info, (W / 2, 20), self.bold, center=True)
        if p.crash_timer > 0:
            self.text(p.crash_reason + " Starting again...", (W / 2, 70), self.bold, RED, True)
        elif p.sep > 0.3:
            self.text("STALL: reduce angle of attack",
                      (W - 260, 60), self.bold, RED, True)
        if p.V * KNOTS > VNE:
            self.text("OVERSPEED: reduce thrust", (W - 260, 90), self.bold, RED, True)
        card = pygame.Rect(14, 44, 390, 196)
        pygame.draw.rect(self.screen, WHITE, card, border_radius=4)
        pygame.draw.rect(self.screen, DIM, card, 2, border_radius=4)
        rows = (
            ("Lift   L = 1/2 x density x speed² x wing area x CL", INK),
            (f"L = 0.5 x {p.rho:.3f} x {p.V:.1f}² x {p.AREA:.1f} x {p.cl:.2f} = {p.lift:,.0f} N", (46, 112, 74)),
            ("Drag   D = 1/2 x density x speed² x wing area x CD", INK),
            (f"D = 0.5 x {p.rho:.3f} x {p.V:.1f}² x {p.AREA:.1f} x {p.cd:.3f} = {p.drag:,.0f} N", RED),
            ("Weight   W = mass x gravity", INK),
            (f"W = {p.MASS:,.0f} x {p.G:.2f} = {p.weight:,.0f} N", (94, 68, 128)),
            ("Thrust   T = throttle x maximum thrust", INK),
            (f"T = {p.thrust / p.MAX_THRUST:.0%} x {p.MAX_THRUST:,.0f} = {p.thrust:,.0f} N", (176, 106, 24)),
        )
        for i, (line, color) in enumerate(rows):
            self.text(line, (26, 54 + i * 22), color=color)
        self.text("kg/m³, m/s, m²   (1 lb of force = 4.45 N)", (26, 248), color=CYAN)
        self.screen.set_clip(None)
        pygame.draw.rect(self.screen, PANEL, (0, VIEW_H, W, H - VIEW_H))
        aoa_bar, thr_bar = sliders
        self.joystick(aoa_bar, p.req_aoa)
        self.text(f"Actual AoA: {p.aoa:+.1f}°   Critical: ~16°", (340, 680), self.bold)
        pygame.draw.line(self.screen, DIM, (0, VIEW_H), (W, VIEW_H), 4)
        self.slider(thr_bar, p.throttle, f"Engine thrust: {p.thrust * LB:,.0f} lb ({p.throttle:.0%})")


TOPICS = {
    "Welcome": "An aircraft in flight is acted on by four forces. In steady, level flight they are in equilibrium: L = W and T = D. Select a force or topic.",
    "Lift": "L = 1/2 rho V^2 S CL. The wing deflects air downwards and creates lower pressure above than below. Lift acts at 90 degrees to the relative airflow.",
    "Weight": "W = m g = 1000 kg x 9.81 m/s^2 = 9,810 N (2,205 lbf). It acts towards the centre of the Earth and stays constant in this model.",
    "Thrust": "The propeller accelerates air rearwards, and the reaction pushes the aircraft forwards. Excess thrust (T > D) is available to accelerate or climb.",
    "Drag": "D = 1/2 rho V^2 S CD. It opposes motion through the air. CD includes parasite drag, induced drag (from making lift) and landing gear drag.",
    "Angle of attack": "The angle between the wing chord line and the relative airflow. It is not pitch attitude. CL rises almost linearly with it until the critical angle.",
    "Stall": "A stall occurs when the critical angle of attack (about 16 degrees here) is exceeded and the flow separates. It is often met at low speed but can occur at any speed.",
    "How to fly": "Set full thrust. Rotate at about 80 kt, then centre the stick. Retract the gear in the climb. Reduce thrust to descend and lower the gear before landing.",
}
ARROWS = {"Lift": (0, -178, (46, 112, 74)), "Weight": (0, 190, (94, 68, 128)),
          "Thrust": (210, 0, (176, 106, 24)), "Drag": (-210, 0, RED)}


# The start page
class Guide:
    START = pygame.Rect(960, 30, 210, 60)

    def __init__(self, view):
        self.view, self.topic = view, "Welcome"
        names = ("Angle of attack", "Stall", "How to fly")
        self.buttons = {n: pygame.Rect(25, 390 + 60 * i, 190, 46) for i, n in enumerate(names)}
        self.demo = SimpleNamespace(V=45, gamma=0.0, pitch=0.05, aoa=3.0, cl=0.36,
                                    sep=0.0, h=600, x=0.0, throttle=0.3, gear=1.0)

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
        hover = rect.collidepoint(pygame.mouse.get_pos())
        box = rect.move(0, -2 if hover else 0)
        pygame.draw.rect(self.view.screen, DIM, rect.move(0, 4), border_radius=4)
        pygame.draw.rect(self.view.screen, color, box, border_radius=4)
        pygame.draw.rect(self.view.screen, INK, box, 2, border_radius=4)
        self.view.text(label, box.center, self.view.bold, center=True)

    def note(self, words, pos, target=None, color=INK):
        if target:
            pygame.draw.line(self.view.screen, color, pos, target, 3)
            pygame.draw.circle(self.view.screen, color, target, 6)
        self.view.tag(words, pos, color)

    def stream(self, start, end, color):
        screen = self.view.screen
        a, b = pygame.Vector2(start), pygame.Vector2(end)
        u = (b - a).normalize()
        side = pygame.Vector2(-u.y, u.x)
        slide = u * ((self.view.clock_t * 12) % 16)      # arrows move along
        pygame.draw.line(screen, color, a + slide, b + slide, 5)
        pygame.draw.polygon(screen, color, [b + slide + u * 14, b + slide + side * 9, b + slide - side * 9])

    def picture(self, angle):
        v, blue = self.view, CYAN
        if self.topic == "Welcome":
            card = pygame.Rect(790, 335, 395, 250)
            pygame.draw.rect(v.screen, WHITE, card, border_radius=4)
            pygame.draw.rect(v.screen, DIM, card, 2, border_radius=4)
            v.text("Why take off INTO the wind?", (808, 347), v.bold)
            rows = ("The wing only feels the air moving past it.",
                    "This plane lifts off at about 80 kt of airspeed.",
                    "", "20 kt headwind:  60 kt over the ground",
                    "No wind:             80 kt over the ground",
                    "20 kt tailwind:    100 kt over the ground", "",
                    "Into wind means a shorter take-off run and a",
                    "steeper climb over obstacles.",
                    "(The flight model itself has no wind.)")
            for i, line in enumerate(rows):
                v.text(line, (808, 377 + i * 20), color=CYAN if 3 <= i <= 5 else INK)
            self.note("L = W : no vertical acceleration", (930, 170))
            self.note("T = D : constant airspeed", (930, 215))
        elif self.topic == "Lift":
            self.note("Lower pressure above", (830, 180), (640, 285), blue)
            self.note("Higher pressure below", (850, 420), (640, 320), RED)
            for y in (310, 345):
                self.stream((430, y), (350, y + 30), blue)
            self.note("Air is turned down", (340, 430), color=blue)
        elif self.topic == "Weight":
            pygame.draw.ellipse(v.screen, (80, 165, 90), (150, 545, 900, 200))
            self.note("W = m g", (850, 470), (610, 440))
        elif self.topic == "Thrust":
            for y in (255, 345):
                self.stream((730, y), (640, y), blue)
                self.stream((480, y), (390, y), blue)
            self.note("Propeller throws air backwards", (370, 200), (450, 255), blue)
        elif self.topic == "Drag":
            for y in (240, 290, 340):
                self.stream((900, y), (840, y), RED)
            self.note("Air pushes back against the plane", (890, 190), color=RED)
        elif self.topic == "Angle of attack":
            c = pygame.Vector2(W / 2, VIEW_H / 2)
            a = math.radians(angle)
            wing = pygame.Vector2(math.cos(a), -math.sin(a)) * 270
            pygame.draw.line(v.screen, INK, c, c + wing, 4)
            for x in range(0, 270, 24):                      # oncoming air, dashed
                pygame.draw.line(v.screen, blue, c + (x, 0), c + (x + 14, 0), 4)
            arc = [c + pygame.Vector2(math.cos(a * i / 12), -math.sin(a * i / 12)) * 240 for i in range(13)]
            pygame.draw.lines(v.screen, RED, False, arc, 5)
            self.note(f"Angle of attack: {angle:.0f}°", (940, 190), color=RED)
            self.note("Wing line", (940, 235))
            self.note("Oncoming air", (900, 350), color=blue)
        elif self.topic == "Stall":
            self.note("Air breaks away and swirls", (330, 170), (500, 270), RED)
            self.note("Less lift, much more drag", (890, 430), color=RED)
        elif self.topic == "How to fly":
            steps = ("1. Full thrust", "2. Joystick up at 80 knots", "3. Let go to the middle",
                     "4. Less thrust to land")
            for i, step in enumerate(steps):
                self.note(step, (940, 160 + 55 * i), color=blue)

    def draw(self, dt):
        v, d = self.view, self.demo
        v.clock_t += dt * 3
        angle = {"Stall": 21.0, "Angle of attack": 6 - 7 * math.cos(v.clock_t / 3)}.get(self.topic, 3.0)
        d.aoa, d.pitch = angle, math.radians(angle)
        d.sep = 1.0 if self.topic == "Stall" else 0.0
        d.cl = 0.8 if d.sep else 0.02 + 0.085 * angle
        d.x += dt * 10
        v.background(d)
        v.airflow(d, dt)
        v.plane(d)
        v.eddies(d)
        for name, (dx, dy, color) in ARROWS.items():
            if self.topic in ARROWS and name != self.topic:
                color = tuple((c + 2 * 215) // 3 for c in color)
            elif self.topic in ("Angle of attack", "Stall"):
                continue                                 # keep the picture clear
            length = math.hypot(dx, dy)
            ux, uy = dx / length, dy / length
            end = (W / 2 + dx, VIEW_H / 2 + dy)
            width = 9 if name == self.topic else 4
            pygame.draw.line(v.screen, color, (W / 2, VIEW_H / 2), end, width)
            pygame.draw.polygon(v.screen, color, [
                (end[0] + ux * 22, end[1] + uy * 22), (end[0] - uy * 10, end[1] + ux * 10),
                (end[0] + uy * 10, end[1] - ux * 10)])
            v.tag(name, (end[0] + ux * 65, end[1] + uy * 42), color)
        self.picture(angle)
        v.text("THE PRINCIPLES OF FLIGHT", (W / 2, 30), v.bold, center=True)
        v.text("Select a force vector or a topic. Vector lengths here are illustrative.", (W / 2, 56), center=True)
        for name, rect in self.buttons.items():
            self.button(rect, name, (232, 214, 160) if name == self.topic else WHITE)
        self.button(self.START, "Start the flight", (196, 216, 196))
        pygame.draw.rect(v.screen, PANEL, (0, VIEW_H, W, H - VIEW_H))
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
    pygame.display.set_caption("THE PRINCIPLES OF FLIGHT")
    plane, view, clock = Aircraft(), Renderer(screen), pygame.time.Clock()
    sliders = [pygame.Rect(52, 612, 136, 136), pygame.Rect(810, 715, 230, 12)]
    active, accumulator = None, 0.0
    gear_button = pygame.Rect(1062, 698, 128, 46)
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
                if gear_button.collidepoint(e.pos) and plane.h > 1:
                    plane.gear_down = not plane.gear_down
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
        guide.button(gear_button, "Gear DOWN" if plane.gear_down else "Gear UP",
                     (196, 216, 196) if plane.gear_down else (232, 214, 160))
        pygame.display.flip()
        await asyncio.sleep(0)


if __name__ == "__main__":
    asyncio.run(main())
