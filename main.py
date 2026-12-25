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
    MAX_THRUST = 4500.0
    MAX_RATE = 25.0

    def __init__(self):
        self.reset()

    def reset(self):
        self.req_aoa, self.throttle = 3.0, 0.0
        self.x, self.h = 0.0, 0.0
        self.vx, self.vy = 0.0, 0.0
        self.aoa, self.sep = 0.0, 0.0
        self.nose, self.q = 0.0, 0.0
        self.crash_timer, self.on_ground, self.crash = 0.0, True, None
        self.gear_down, self.gear, self.crash_reason = True, 1.0, ""
        self.brake_out, self.brake = False, 0.0
        self.wheel_brake = False
        self.forces()

    def forces(self):
        a = math.radians(self.aoa)
        self.V = math.hypot(self.vx, self.vy)
        self.gamma = math.atan2(self.vy, self.vx) if self.V > 0.5 else 0.0
        self.rho = 1.225 * (1 - 2.25577e-5 * self.h) ** 4.2559
        cl_att = 0.02 + 0.085 * self.aoa
        cd_att = 0.027 + cl_att ** 2 / (math.pi * 0.65 * self.ASPECT)
        cd_att += 0.0004 * max(0, abs(self.aoa) - 6) ** 2 + 0.00008 * (self.req_aoa - 3) ** 2
        cl_st = math.sin(2 * a)
        cd_st = 0.18 + 2 * math.sin(a) ** 2
        s = self.sep
        self.cl = (1 - s) * cl_att + s * cl_st
        self.cd = (1 - s) * cd_att + s * cd_st + 0.015 * self.gear   # wheels add drag
        self.cd *= 1 + 0.9 * self.brake          # airbrake: drag x 1.9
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
        self.brake += max(-dt, min(dt, self.brake_out - self.brake))
        target = self.req_aoa
        if self.req_aoa == 3.0 and self.h > 0 and self.V > 15:
            steady = math.asin(max(-0.5, min(0.5, (self.thrust - self.drag) / self.weight)))
            nudge = 0.4 * math.degrees(self.gamma - steady)
            target -= max(-4.0, min(4.0, nudge))
            target = min(target, max(self.req_aoa, 13.0))
        # nose turns slowly towards the joystick angle
        height = self.h - self.floor()
        if (not self.on_ground and height < 60 and self.vy < 0 and self.gear > 0.95
                and self.req_aoa >= 3 and self.throttle < 0.6 and self.V > 25):
            wanted_sink = -max(1.5, height * 0.15)
            load = 1 + max(-0.2, min(0.6, (wanted_sink - self.vy) * 0.25))
            cl = load * self.weight / (0.5 * self.rho * self.V ** 2 * self.AREA)
            target = max(-2.0, min(12.0, (cl - 0.02) / 0.085))
        speed = math.hypot(self.vx, self.vy)
        if self.on_ground:
            # On its wheels the nose only lifts if you pull up with enough airflow
            pull = max(0.0, self.req_aoa - 3)
            wanted = min(13.0, 3 + pull) * smooth((speed - 22) / 12) if pull else 0.0
            turn = 8.0 * (math.radians(wanted) - self.nose)
        else:
            turn = 8.0 * math.radians(target - self.aoa) * max(0.15, min(1.0, (speed / 35) ** 2))
        self.q += (turn - 4.5 * self.q) * dt
        self.q = max(-limit, min(limit, self.q))
        self.nose += self.q * dt
        if self.on_ground and self.nose < 0:          # the nose wheel holds the front up
            self.nose, self.q = 0.0, 0.0
        flight_path = math.atan2(self.vy, self.vx) if math.hypot(self.vx, self.vy) > 0.5 else 0.0
        self.aoa = math.degrees(math.remainder(self.nose - flight_path, math.tau))
        target = smooth((self.aoa - 14) / 8) if self.aoa > 0 else smooth((-self.aoa - 11) / 7)
        self.sep += (target - self.sep) * dt / 0.3
        self.forces()
        cg, sg = math.cos(self.gamma), math.sin(self.gamma)
        fx = self.thrust * math.cos(self.pitch) - self.drag * cg - self.lift * sg
        fy = (self.thrust * math.sin(self.pitch) - self.drag * sg
              + self.lift * cg - self.weight)
        self.on_ground = self.h <= self.floor() + 0.05 and fy <= 0
        if self.on_ground:
            if self.vx > 0:
                grip = 0.5 if self.wheel_brake else 0.025
                fx -= (0.6 if self.gear < 0.95 else grip) * -fy
            self.vx = max(0.0, self.vx + fx / self.MASS * dt)
            self.vy = 0.0
        else:
            self.vx += fx / self.MASS * dt
            self.vy += fy / self.MASS * dt
        self.x += self.vx * dt
        self.h += self.vy * dt
        floor = self.floor()
        if self.h < floor:
            if not self.on_ground and self.vy < -0.5:
                self.touch_down()
                if self.crash_timer > 0:
                    return
            self.h, self.vy = floor, max(0.0, self.vy)

    def parts(self):
        """How far (pixels) each part reaches below the centre of the aircraft."""
        c, n = math.cos(self.nose), math.sin(self.nose)

        def below(X, Y, radius=0):
            return (X * n - Y * c) * 45 + radius

        reach = {"belly": max(below(-1, -0.66), below(1, -0.5)), "nose": below(-3.66, 0),
                 "tail": below(3.9, 0.05), "top": max(below(3.75, 1.68), below(-0.5, 1.08))}
        if self.gear > 0.95:
            reach["wheels"] = max(below(-2.3, -0.9, 14), below(0.3, -0.9, 14))
        return reach

    def floor(self):
        return (max(self.parts().values()) - 54) / 4

    def touch_down(self):
        reach = self.parts()
        part = max(reach, key=reach.get)
        angle = math.degrees(math.atan2(-self.vy, abs(self.vx)))
        speed = math.hypot(self.vx, self.vy)
        attitude = math.degrees(math.remainder(self.nose, math.tau))
        limit = 10 if part == "wheels" else 4
        if -self.vy <= limit and -10 < attitude < 18 and part not in ("top", "nose"):
            self.on_ground = True
            if self.req_aoa <= 3:                     # settle, do not bounce back up
                self.nose, self.q = 0.0, 0.0
            return
        kind = "dive" if angle > 30 else "slide" if speed > 30 else "thud"
        self.crash = (kind, speed, 1 if self.vx >= 0 else -1, self.vx, self.vy, self.nose)
        self.crash_reason = {"dive": "Flew into the ground nose first.",
                             "slide": "Hit the runway at speed and broke up.",
                             "thud": "Dropped too hard."}[kind]
        if part == "belly" and kind != "dive":
            self.crash_reason = "Hit the ground with the wheels up."
        self.crash_timer = 4.5
        self.h = self.floor()
        self.vx = self.vy = self.sep = 0.0
        self.forces()
        self.thrust = 0.0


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
            self.air = [[complex(random.uniform(-14, 14), random.uniform(-7, 7))] for _ in range(350)]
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
        self.flow, self.debris, self.age = Airflow(), None, 0.0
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

        drop = 54 + p.h * 4
        if drop < 900:
            pygame.draw.polygon(self.screen, (205, 199, 182), [
                at(-1400, -drop), at(1400, -drop), at(1400, -drop - 1500), at(-1400, -drop - 1500)])
            for i in range(28):
                x = (i * 100 - p.x * 4) % 2800 - 1400
                pygame.draw.line(self.screen, CYAN, at(x, -drop - 15), at(x + 45, -drop - 15), 6)

    def airflow(self, p, dt):
        if p.V < 3:
            return
        self.flow.step(p, dt, -(54 + p.h * 4) / 45)
        floor = -(54 + p.h * 4) / 45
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

    def explosion(self, p, dt):
        if p.crash_timer <= 0:
            self.debris = None
            return
        kind, speed, way, vx, vy, nose = p.crash
        ground = VIEW_H / 2 + 54 + p.h * 4
        size = max(0.5, min(2.0, speed / 80))
        fire = [(255, 220, 90), (245, 140, 30), (200, 60, 30), (90, 85, 80)]
        if self.debris is None:
            self.debris, self.age = [], 0.0
            self.pieces = self.break_up(kind, way, vx, vy, nose, ground)
            for i in range(int(90 * size)):
                if kind == "dive":                    # tall column thrown upwards
                    v = (random.gauss(0, 80), -random.uniform(40, 420) * size)
                    spot = (W / 2 + random.gauss(0, 12), ground)
                elif kind == "slide":                 # wreckage carries on forwards
                    v = (way * random.uniform(40, 650) * size, -random.uniform(0, 140))
                    spot = (W / 2 + random.gauss(0, 30), ground - 8)
                else:
                    v = (random.gauss(0, 90), -random.uniform(0, 90))
                    spot = (W / 2 + random.gauss(0, 40), ground)
                color = random.choice(fire if kind != "thud" else [(150, 135, 110), (90, 85, 80)])
                self.debris.append([*spot, *v, color, random.uniform(3, 11) * size])
        self.age += dt
        if kind == "dive":
            pygame.draw.ellipse(self.screen, (60, 50, 40), (W / 2 - 70 * size, ground - 8, 140 * size, 22))
            if self.age < 0.6:                        # shock wave
                r = 40 + 600 * self.age
                pygame.draw.circle(self.screen, (250, 180, 60), (W / 2, int(ground)), int(r), 4)
        elif kind == "slide":
            length = min(560, 500 * self.age * size)
            pygame.draw.line(self.screen, (60, 50, 40), (W / 2, ground + 4), (W / 2 + way * length, ground + 4), 9)
        for part in self.pieces:                      # gravity, bounce, friction
            image, pos, vel = part[0], part[1], part[2]
            vel.y += 500 * dt
            pos += vel * dt
            part[3] += part[4] * dt
            turned = pygame.transform.rotozoom(image, part[3], 1)
            low = pos.y + min(image.get_size()) * 0.35
            if low > ground:
                pos.y -= low - ground
                if vel.y > 60:                        # bounce and lose energy
                    vel.y *= -0.3
                    vel.x *= 0.75
                    part[4] *= 0.6
                else:
                    vel.y = 0
                    vel.x -= math.copysign(min(abs(vel.x), 260 * dt), vel.x)
                    part[4] *= max(0.0, 1 - 6 * dt)
            self.screen.blit(turned, turned.get_rect(center=pos))
            if self.age < 2.5 and random.random() < 4 * dt:      # burning wreckage
                self.debris.append([pos.x, pos.y, random.gauss(0, 15), -40, (90, 85, 80), 4])
        for d in self.debris:
            d[0] += d[2] * dt
            d[1] += d[3] * dt
            d[2] *= 1 - 1.4 * dt
            d[3] += (-50 if d[4] == (90, 85, 80) else 260) * dt
            if d[1] > ground:
                d[1], d[3] = ground, 0
            radius = d[5] * max(0.0, 1 - self.age / 3.5) * (1 + self.age)
            if radius >= 1:
                pygame.draw.circle(self.screen, d[4], (int(d[0]), int(d[1])), int(radius))

    def break_up(self, kind, way, vx, vy, nose, ground):
        """Cut the aircraft into pieces. Each starts with the impact velocity."""
        pieces = []
        cuts = [self.body.subsurface((x, 0, w, 240)).copy() for x, w in ((0, 130), (130, 80), (210, 90), (300, 120))]
        cuts = [c.subsurface(c.get_bounding_rect()).copy() for c in cuts]
        offsets = [-145, -40, 45, 135]                # where each sat, pixels forward
        for image, along in zip(cuts + [self.wheel, self.wheel, self.prop], offsets + [-15, 100, 162]):
            pos = pygame.Vector2(W / 2 + math.cos(nose) * along, min(ground - 20, ground - 40 - math.sin(nose) * along))
            if kind == "dive":                        # stops dead, pieces thrown sideways
                vel = pygame.Vector2(vx * 2 + random.gauss(0, abs(vy) * 1.6), -random.uniform(0.3, 1.0) * abs(vy) * 3)
            elif kind == "slide":                     # momentum carries them along
                vel = pygame.Vector2(vx * 4 * random.uniform(0.4, 1.0), -abs(vy) * 4 - random.uniform(30, 220))
            else:
                vel = pygame.Vector2(vx * 4 + random.gauss(0, 50), -random.uniform(40, 140))
            spin = random.uniform(-400, 400) if kind != "thud" else random.uniform(-90, 90)
            pieces.append([image, pos, vel, math.degrees(nose), spin])
        return pieces

    def plane(self, p):
        for X in (-2.3, 0.3):                       # landing gear
            wheel = self.to_screen(complex(X, -0.25 - 0.65 * p.gear), p.pitch)
            top = self.to_screen(complex(X, -0.2), p.pitch)
            pygame.draw.line(self.screen, INK, top, wheel, 6)
            self.screen.blit(self.wheel, self.wheel.get_rect(center=wheel))
        self.sprite(self.body, (W / 2, VIEW_H / 2), p.pitch)
        if p.brake > 0:                             # airbrake panel lifts up
            base = complex(0.9, 0.42)
            edge = base + cmath.rect(0.95, math.radians(70 * p.brake))
            pygame.draw.line(self.screen, RED, self.to_screen(base, p.pitch), self.to_screen(edge, p.pitch), 7)
        hinge = complex(3.05, 0.1)
        tip = hinge + cmath.rect(0.85, math.radians((p.req_aoa - 3) * 1.6))
        pygame.draw.line(self.screen, INK, self.to_screen(hinge, p.pitch), self.to_screen(tip, p.pitch), 6)
        spin = abs(math.sin(self.clock_t * (8 + 40 * p.throttle)))
        blade = pygame.transform.smoothscale(self.prop, (12, 10 + int(80 * spin)))
        self.sprite(blade, self.to_screen(complex(-3.6, 0), p.pitch), p.pitch)

    def sprite(self, image, centre, pitch):
        turned = pygame.transform.rotozoom(image, math.degrees(pitch), 1)
        self.screen.blit(turned, turned.get_rect(center=centre))

    def tag(self, words, center, color):
        img = self.bold.render(words, True, color, PANEL)
        self.screen.blit(img, img.get_rect(center=center))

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

    def gauge(self, x, title, value, lo, hi, step, digits, red=None, bug=None, scale=1):
        centre = pygame.Vector2(x, 672)

        def aim(v):
            a = math.radians(135 + 270 * (max(lo, min(hi, v)) - lo) / (hi - lo))
            return pygame.Vector2(math.cos(a), math.sin(a))

        pygame.draw.circle(self.screen, (120, 124, 130), centre, 68)
        pygame.draw.circle(self.screen, (14, 15, 17), centre, 63)
        for i in range(int((hi - lo) / step) + 1):
            mark = lo + i * step
            color = (235, 70, 60) if red is not None and mark >= red else (230, 232, 235)
            pygame.draw.line(self.screen, color, centre + aim(mark) * 53, centre + aim(mark) * 62, 2)
            self.text(f"{mark / scale:g}", centre + aim(mark) * 42, color=color, center=True)
        if bug is not None:                           # what the stick is asking for
            pygame.draw.line(self.screen, (255, 80, 220), centre + aim(bug) * 46, centre + aim(bug) * 66, 5)
        pygame.draw.line(self.screen, WHITE, centre, centre + aim(value) * 55, 4)
        pygame.draw.circle(self.screen, (120, 124, 130), centre, 6)
        self.text(title, (x, 715), color=(190, 195, 200), center=True)
        self.text(digits, (x, 748), color=WHITE, center=True)

    def throttle_lever(self, rect, amount, thrust):
        self.text("THROTTLE", (rect.centerx, 614), color=WHITE, center=True)
        pygame.draw.rect(self.screen, (10, 10, 12), rect, border_radius=6)
        y = rect.bottom - amount * rect.h
        pygame.draw.line(self.screen, (150, 154, 160), (rect.centerx, rect.bottom), (rect.centerx, y), 6)
        pygame.draw.rect(self.screen, (15, 15, 15), (rect.centerx - 30, y - 9, 60, 18), border_radius=6)
        pygame.draw.rect(self.screen, (200, 200, 205), (rect.centerx - 30, y - 9, 60, 18), 2, border_radius=6)
        self.text(f"{amount:.0%}  {thrust * LB:,.0f} lb", (rect.centerx, 750), color=WHITE, center=True)

    def stick(self, rect, req):
        c = pygame.Vector2(rect.center)
        pygame.draw.circle(self.screen, (25, 26, 29), c, 66)
        pygame.draw.circle(self.screen, (120, 124, 130), c, 66, 3)
        u = (req - 3) / 17 if req >= 3 else (req - 3) / 13
        knob = c + (0, 46 * math.copysign(abs(u) ** (1 / 1.5), u))
        pygame.draw.line(self.screen, (170, 174, 180), c, knob, 10)
        pygame.draw.circle(self.screen, (12, 12, 12), knob, 23)
        pygame.draw.circle(self.screen, (200, 60, 50), knob + (0, -6), 7)
        for words, y in (("PUSH", -53), ("PULL", 53)):
            self.text(words, c + (38, y * 0.7), color=(190, 195, 200), center=True)

    def draw(self, p, sliders, dt):
        self.clock_t += dt * p.V / 50 * 3
        self.screen.set_clip((0, 0, W, VIEW_H))
        self.background(p)
        self.airflow(p, dt)
        if p.crash_timer <= 0:
            self.plane(p)
            self.eddies(p)
        self.explosion(p, dt)
        g = p.gamma
        if p.crash_timer <= 0:
            self.arrow(g + math.pi / 2, p.lift, (46, 112, 74), "Lift")
            self.arrow(-math.pi / 2, p.weight, (94, 68, 128), "Weight")
            self.arrow(p.pitch, p.thrust, (176, 106, 24), "Thrust")
            self.arrow(g + math.pi, p.drag, RED, "Drag")
        if p.crash_timer > 0:
            self.text(p.crash_reason + " Starting again...", (W - 370, 70), self.bold, RED, True)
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
            (f"D = 0.5 x {p.rho:.3f} x {p.V:.1f}² x {p.AREA:.1f} x {p.cd:.3f} = {p.drag:,.0f} N" + ("  (brake x1.9)" if p.brake_out else ""), RED),
            ("Weight   W = mass x gravity", INK),
            (f"W = {p.MASS:,.0f} x {p.G:.2f} = {p.weight:,.0f} N", (94, 68, 128)),
            ("Thrust   T = throttle x maximum thrust", INK),
            (f"T = {p.thrust / p.MAX_THRUST:.0%} x {p.MAX_THRUST:,.0f} = {p.thrust:,.0f} N", (176, 106, 24)),
        )
        for i, (line, color) in enumerate(rows):
            self.text(line, (26, 54 + i * 22), color=color)
        self.text("kg/m³, m/s, m²   (1 lb of force = 4.45 N)", (26, 248), color=CYAN)
        if not p.gear_down and p.h < 150 and p.vy < -1:
            self.text("GEAR IS UP: lower it to land", (W - 260, 120), self.bold, RED, True)
        self.screen.set_clip(None)
        pygame.draw.rect(self.screen, (52, 56, 62), (0, VIEW_H, W, H - VIEW_H))
        pygame.draw.rect(self.screen, (25, 26, 29), (0, VIEW_H, W, 5))
        stick_box, lever = sliders
        self.stick(stick_box, p.req_aoa)
        self.gauge(265, "IAS", p.V * KNOTS, 0, 300, 50, f"{p.V * KNOTS:.0f} kt", red=VNE)
        self.gauge(410, "AOA", p.aoa, -10, 25, 5, f"{p.aoa:+.1f}°", red=16, bug=p.req_aoa)
        height = max(0.0, p.h - p.floor()) * FEET
        self.gauge(555, "ALT", height, 0, 5000, 1000, f"{height:,.0f} ft", scale=1000)
        self.gauge(700, "V/S", p.vy * FPM, -4000, 4000, 2000, f"{p.vy * FPM:+,.0f}", scale=1000)
        self.throttle_lever(lever, p.throttle, p.thrust)


PAGES = (
    ("Before you fly", "parts", "This is a light, single-engine aircraft with a mass of 1,000 kg. Before flying it, it helps to know what each part is for.\nThe wing carries the weight. The tail keeps the aircraft pointing steadily, and the hinged elevator on it raises or lowers the nose.\nThe propeller pulls the aircraft along. The wheels and the airbrake can be moved in flight. Both change how much the air holds you back."),
    ("Four forces", "forces", "Everything the aircraft does comes from four forces. Click an arrow to read about one.\nIn straight and level flight at a steady speed they cancel in pairs: lift equals weight, and thrust equals drag.\nCancelling does not mean stopping. It means nothing changes. When one force grows, the aircraft speeds up, slows down or curves until they balance again."),
    ("Newton's laws", "newton", "Isaac Newton published three laws of motion in 1687. An aircraft obeys all of them.\nFirst law: an object keeps a steady velocity unless a net force acts on it. In steady flight the four forces add up to zero.\nSecond law: acceleration equals net force divided by mass, a = F / m. This simulator uses it 120 times every second.\nThird law: every force has an equal and opposite partner. Wings and propellers push air one way and are pushed the other."),
    ("How a wing lifts", "lift", "A wing meets the air at a small angle and leaves it moving slightly downwards. Pushing air down takes force. By Newton's third law, the air pushes back up on the wing just as hard.\nYou can also measure it as pressure: lower on top, higher underneath. This is not a second source of lift. It is how the force reaches the wing.\nYou may hear that air over the top must meet the air underneath at the back edge. It does not have to. Air over the top actually arrives first."),
    ("Angle of attack", "curve", "Angle of attack is the angle between the wing and the oncoming air. It is not the angle of the nose above the horizon.\nThe graph is calculated by this simulator. Lift rises steadily with angle of attack, reaches a peak near 15 to 16 degrees, then falls. That fall, shaded red, is the stall.\nSpeed matters too. Lift grows with the square of airspeed, so a slow aircraft needs a larger angle to carry the same weight."),
    ("Drag", "drag", "Drag comes in two main kinds. Parasite drag is the cost of pushing a shape through the air. It grows with the square of speed.\nInduced drag is the price of making lift. It is largest when flying slowly, at a high angle of attack.\nAdd them together and there is a speed where total drag is smallest. Fly faster or slower than that and you need more thrust to stay level."),
    ("The stall", "stall", "Air can only follow the curve of the wing up to a point. Past the critical angle it breaks away from the upper surface and churns.\nLift drops and drag rises sharply. A stall has nothing to do with the engine stopping.\nThis aircraft stalls at about 73 knots in level flight. Pull up hard and it can stall at a much higher speed, because the angle is what counts.\nTo recover: push the joystick up to lower the nose, then add power."),
    ("Taking off", "takeoff", "Set full thrust. At first the elevator does almost nothing, because too little air is flowing over it.\nAt about 80 knots, pull the joystick down, towards you, to raise the nose. The wing meets the air at a bigger angle, lift exceeds weight and you leave the ground.\nOnce climbing, return the joystick to the middle and raise the wheels. Less drag means a better climb."),
    ("Wind and the runway", "wind", "The wing responds to airspeed, the speed of the air passing it. The runway only cares about your speed over the ground.\nFacing into a 20 knot wind, you already have 20 knots of airspeed while parked. You need only 60 knots over the ground to have 80 over the wing.\nLower ground speed means a shorter roll and gentler wear on the tyres. Landing into wind helps in the same way."),
    ("Coming down", "landing", "To descend, reduce thrust. Drag is now greater than thrust, so the aircraft trades height for the energy it needs.\nThe airbrake multiplies drag by 1.9, letting you come down more steeply without building up speed.\nAfter touchdown, close the throttle and switch on the wheel brakes. Lower the wheels before you reach the ground. Keep the joystick in the middle or pulled slightly down and the aircraft will soften the last few metres."),
    ("What is simplified", "parts", "A model leaves things out. Knowing which is part of understanding it.\nThere is no wind, and the aircraft cannot roll or turn. Thrust does not fall as speed rises, as it would with a real propeller.\nThe airflow picture is a flat, idealised calculation, and the churning air in a stall is an illustration.\nThe flight helper that steadies the aircraft and softens landings does a job a pilot would normally do."),
)
FORCES = {
    "Lift": "Made mainly by the wing, at right angles to the oncoming air. It depends on air density, airspeed squared, wing area and the lift coefficient.",
    "Weight": "Newton's law of gravitation: the Earth pulls on every mass. Near the ground, mass times 9.81: 1,000 kg x 9.81 = 9,810 newtons. It points to the centre of the Earth whatever the aircraft is doing.",
    "Thrust": "The propeller is a small rotating wing. It throws air backwards, and by Newton's third law the air pushes the aircraft forwards.",
    "Drag": "The air's resistance, pointing back along the flight path. Wheels and airbrake both add to it.",
}
ARROWS = {"Lift": (0, -170, (46, 112, 74)), "Weight": (0, 180, (94, 68, 128)),
          "Thrust": (240, 0, (176, 106, 24)), "Drag": (-240, 0, RED)}
FIG = pygame.Vector2(825, 370)


class Guide:
    START = pygame.Rect(1000, 30, 160, 40)
    BACK = pygame.Rect(900, 700, 120, 40)
    NEXT = pygame.Rect(1040, 700, 120, 40)

    def __init__(self, view):
        self.view, self.page, self.force = view, 0, None
        self.title_font, self.body = pygame.font.Font(None, 46), pygame.font.Font(None, 23)
        self.demo = SimpleNamespace(V=45, gamma=0.0, pitch=0.05, aoa=3.0, cl=0.3, sep=0.0, h=600,
                                    x=0.0, throttle=0.3, gear=1.0, req_aoa=3.0, brake=0.0)

    def click(self, pos):
        last = self.page == len(PAGES) - 1
        if self.START.collidepoint(pos) or (last and self.NEXT.collidepoint(pos)):
            return True
        if self.NEXT.collidepoint(pos):
            self.page, self.force = self.page + 1, None
        if self.BACK.collidepoint(pos) and self.page:
            self.page, self.force = self.page - 1, None
        if PAGES[self.page][1] == "forces":
            x, y = pygame.Vector2(pos) - FIG
            for name, (dx, dy, _) in ARROWS.items():
                n = math.hypot(dx, dy)
                if 30 < (x * dx + y * dy) / n < n + 70 and abs(x * dy - y * dx) / n < 35:
                    self.force = name
        return False

    def button(self, rect, label, color):
        screen = self.view.screen
        hover = rect.collidepoint(pygame.mouse.get_pos())
        pygame.draw.rect(screen, (20, 21, 24), rect, border_radius=6)
        face = rect.inflate(-6, -6)
        pygame.draw.rect(screen, (90, 95, 104) if hover else (70, 74, 82), face, border_radius=4)
        lamp = (90, 95, 100) if color == WHITE else color
        pygame.draw.rect(screen, lamp, (face.x + 7, face.y + 7, 8, face.h - 14))
        self.view.text(label.upper(), face.center, self.view.bold, WHITE, center=True)

    def arrow(self, start, end, color, width=4):
        a, b = pygame.Vector2(start), pygame.Vector2(end)
        u = (b - a).normalize()
        side = pygame.Vector2(-u.y, u.x)
        pygame.draw.line(self.view.screen, color, a, b, width)
        pygame.draw.polygon(self.view.screen, color, [b + u * 14, b + side * 7, b - side * 7])

    def label(self, words, pos, target=None, color=INK):
        if target:
            pygame.draw.aaline(self.view.screen, color, pos, target)
            pygame.draw.circle(self.view.screen, color, target, 4)
        img = self.body.render(words, True, color, PANEL)
        self.view.screen.blit(img, img.get_rect(center=pos))

    def paragraphs(self, words, y):
        for para in words.split("\n"):
            line = ""
            for word in para.split():
                if self.body.size(line + word)[0] > 390:
                    self.view.text(line, (50, y), self.body)
                    line, y = "", y + 23
                line += word + " "
            self.view.text(line, (50, y), self.body)
            y += 39

    def graph(self, xlabel, ylabel, xr, yr, curves):
        screen, box = self.view.screen, pygame.Rect(560, 150, 560, 420)

        def at(x, y):
            return (box.x + (x - xr[0]) / (xr[1] - xr[0]) * box.w, box.bottom - (y - yr[0]) / (yr[1] - yr[0]) * box.h)

        for i in range(6):
            x, y = xr[0] + i * (xr[1] - xr[0]) / 5, yr[0] + i * (yr[1] - yr[0]) / 5
            pygame.draw.line(screen, DIM, at(x, yr[0]), at(x, yr[1]))
            pygame.draw.line(screen, DIM, at(xr[0], y), at(xr[1], y))
            self.label(f"{x:g}", (at(x, 0)[0], box.bottom + 16))
            self.label(f"{y:g}", (box.x - 30, at(xr[0], y)[1]))
        for name, color, pts in curves:
            pygame.draw.lines(screen, color, False, [at(*p) for p in pts], 3)
        for i, (name, color, _) in enumerate(curves):
            self.label(name, (box.x + 90 + i * 180, box.y - 22), color=color)
        self.label(xlabel, (box.centerx, box.bottom + 44))
        self.label(ylabel, (box.x, box.y - 46))
        return at

    def curve_figure(self):
        test, pts = Aircraft(), []
        for a in range(0, 25):
            test.aoa, test.sep = a, smooth((a - 14) / 8)
            test.forces()
            pts.append((a, test.cl))
        peak = max(pts, key=lambda point: point[1])
        left = 560 + peak[0] / 25 * 560
        pygame.draw.rect(self.view.screen, (240, 213, 206), (left, 150, 1120 - left, 420))
        at = self.graph("angle of attack (degrees)", "lift coefficient CL", (0, 25), (0, 1.5),
                        [("lift coefficient", CYAN, pts)])
        self.label("STALL starts at the peak", (770, 180), at(*peak), RED)
        self.label("stalled: lift falls", (1025, 500), at(*pts[20]), RED)
        self.label("more angle, more lift", (940, 440), at(*pts[8]), CYAN)

    def drag_figure(self):
        para, induced = [], []
        for kt in range(80, 251, 5):
            q = 0.5 * 1.225 * (kt / KNOTS) ** 2 * 9.0
            para.append((kt, q * 0.027))
            induced.append((kt, q * (9810 / q) ** 2 / (math.pi * 0.65 * 7)))
        total = [(a, b + c) for (a, b), (_, c) in zip(para, induced)]
        at = self.graph("airspeed (knots), level flight, wheels up", "drag (newtons)", (80, 250), (0, 2500),
                   [("parasite", CYAN, para), ("induced", (176, 106, 24), induced), ("total", RED, total)])
        best = min(total, key=lambda point: point[1])
        self.label("least total drag", (700, 250), at(*best), RED)
        self.label("slow: induced drag high", (770, 500), at(*induced[2]), (176, 106, 24))
        self.label("fast: parasite drag high", (900, 210), at(*para[-6]), CYAN)

    def plane_figure(self, kind, dt):
        v, d = self.view, self.demo
        d.aoa = {"stall": 21.0, "takeoff": 11.0, "landing": 5.0, "lift": 7.0}.get(kind, 3.0)
        d.pitch, d.sep = math.radians(d.aoa), 1.0 if kind == "stall" else 0.0
        d.cl = 0.8 if d.sep else 0.02 + 0.085 * d.aoa
        d.brake = 1.0 if kind == "landing" else 0.0
        v.background(d)
        v.airflow(d, dt)
        v.plane(d)
        v.eddies(d)
        picture = v.screen.subsurface((265, 80, 670, 440)).copy()
        v.screen.fill(PANEL)
        v.screen.blit(picture, (490, 150))
        pygame.draw.rect(v.screen, DIM, (490, 150, 670, 440), 1)

    def draw(self, dt):
        v = self.view
        v.clock_t += dt * 3
        title, kind, words = PAGES[self.page]
        v.screen.fill(PANEL)
        if kind == "curve":
            self.curve_figure()
        elif kind == "drag":
            self.drag_figure()
        elif kind == "newton":
            rows = (("1st law: forces balanced, speed stays the same", None),
                    ("2nd law: 4,500 N / 1,000 kg = 4.5 m/s² (before drag)", "go"),
                    ("3rd law: propeller pushes air back, air pushes plane forward", "pair"))
            for i, (caption, mode) in enumerate(rows):
                y = 200 + i * 150
                v.text(caption, (540, y - 70), v.bold)
                v.screen.blit(pygame.transform.rotozoom(v.body, 0, 0.5), (720, y - 50))
                if mode is None:
                    self.arrow((720, y + 10), (620, y + 10), RED)
                    self.arrow((930, y + 10), (1030, y + 10), (176, 106, 24))
                else:
                    self.arrow((930, y + 10), (1100, y + 10), (176, 106, 24), 7)
                if mode == "pair":
                    self.arrow((720, y + 10), (550, y + 10), CYAN, 7)
        elif kind == "wind":
            for i, (name, ground, wind) in enumerate((("Into a 20 kt wind", 60, 20), ("Still air", 80, 0),
                                                      ("20 kt wind from behind", 100, -20))):
                y = 190 + i * 140
                self.label(name, (590, y - 25))
                v.screen.blit(pygame.transform.rotozoom(v.body, 0, 0.4), (500, y - 30))
                if wind:
                    self.arrow((720, y + 18), (680, y + 18) if wind > 0 else (760, y + 18), CYAN if wind > 0 else RED)
                self.arrow((790, y), (790 + ground * 3, y), INK, 8)
                self.label(f"over the ground {ground} kt", (900, y - 20))
                self.arrow((790, y + 34), (1030, y + 34), (46, 112, 74), 8)
                self.label("over the wing 80 kt", (900, y + 56), color=(46, 112, 74))
        else:
            self.plane_figure(kind, dt)
        if kind == "parts":
            for name, spot, place in (("Propeller", (162, 0), (1080, 280)), ("Cockpit", (20, -36), (930, 230)),
                                      ("Wing", (0, 0), (900, 500)), ("Fin", (-153, -54), (600, 240)),
                                      ("Elevator", (-162, -5), (580, 450)), ("Wheels", (104, 40), (1040, 500))):
                self.label(name, place, FIG + spot)
        elif kind == "forces":
            for name, (dx, dy, color) in ARROWS.items():
                self.arrow(FIG, FIG + (dx, dy), color, 8 if name == self.force else 3)
                self.label(name, FIG + (dx, dy) + pygame.Vector2(dx, dy).normalize() * 45, color=color)
            if self.force:
                title, words = self.force, FORCES[self.force] + "\nClick another arrow to compare."
        elif kind == "lift":
            self.arrow(FIG, FIG + (0, -160), (46, 112, 74))
            self.label("lower pressure", (990, 250), FIG + (30, -18), CYAN)
            self.label("higher pressure", (990, 500), FIG + (30, 22), RED)
            for y in (20, 55):
                self.arrow(FIG + (-190, y), FIG + (-280, y + 35), CYAN)
            self.label("air leaves heading down", (640, 500), color=CYAN)
        elif kind == "takeoff":
            self.label("nose raised, wing at about 11 degrees", (825, 555))
        elif kind == "landing":
            self.label("airbrake out", (990, 260), FIG + (-55, -45), RED)
        elif kind == "stall":
            self.label("air has separated", (700, 220), FIG + (-60, -40), RED)
        pygame.draw.rect(v.screen, (28, 40, 62), (0, 0, W, 24))
        v.text(f"PILOT'S HANDBOOK   SECTION {self.page + 1}", (50, 5), color=WHITE)
        v.text(title.upper(), (50, 44), self.title_font, (28, 40, 62))
        pygame.draw.line(v.screen, INK, (50, 88), (440, 88), 2)
        self.paragraphs(words, 112)
        v.text(f"{self.page + 1} of {len(PAGES)}", (50, 712), self.body)
        self.button(self.START, "To cockpit", WHITE)
        if self.page:
            self.button(self.BACK, "Back", WHITE)
        self.button(self.NEXT, "Start flying" if self.page == len(PAGES) - 1 else "Next", WHITE)


async def main():
    pygame.mixer.pre_init(44100, -16, 1)
    pygame.init()
    alarms = Warnings()
    screen = pygame.display.set_mode((W, H), 0 if sys.platform == "emscripten" else pygame.SCALED | pygame.RESIZABLE)
    pygame.display.set_caption("THE PRINCIPLES OF FLIGHT")
    plane, view, clock = Aircraft(), Renderer(screen), pygame.time.Clock()
    sliders = [pygame.Rect(30, 612, 136, 136), pygame.Rect(842, 630, 16, 104)]
    active, accumulator = None, 0.0
    gear_button = pygame.Rect(960, 708, 210, 46)
    brake_button = pygame.Rect(960, 659, 210, 46)
    wheel_button = pygame.Rect(960, 610, 210, 46)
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
                if gear_button.collidepoint(e.pos) and not plane.on_ground:
                    plane.gear_down = not plane.gear_down
                if brake_button.collidepoint(e.pos):
                    plane.brake_out = not plane.brake_out
                if wheel_button.collidepoint(e.pos):
                    plane.wheel_brake = not plane.wheel_brake
                if guide_button.collidepoint(e.pos):
                    in_guide, active = True, None
                    continue
                active = next((i for i, r in enumerate(sliders)
                               if r.inflate(30, 30).collidepoint(e.pos)), None)
            if e.type == pygame.MOUSEBUTTONUP:
                active = None
        if active is not None:
            r = sliders[active]
            frac = max(0.0, min(1.0, (r.bottom - pygame.mouse.get_pos()[1]) / r.h))
            if active == 0:
                u = max(-1.0, min(1.0, (pygame.mouse.get_pos()[1] - r.centery) / 46))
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
        guide.button(guide_button, "Handbook", WHITE)
        guide.button(wheel_button, "Wheel brakes " + ("ON" if plane.wheel_brake else "off"),
                     (235, 80, 60) if plane.wheel_brake else WHITE)
        guide.button(brake_button, "Airbrake " + ("OUT" if plane.brake_out else "in"),
                     (240, 180, 50) if plane.brake_out else WHITE)
        guide.button(gear_button, "Gear " + ("DOWN" if plane.gear_down else "UP"),
                     WHITE if plane.gear_down else (232, 214, 160))
        pygame.display.flip()
        await asyncio.sleep(0)


if __name__ == "__main__":
    asyncio.run(main())
