"""Pointer tremor: Gaussian sigma with rare saccade overshoot."""
import random


class Tremor:
    def __init__(self, sigma_px=1.4, saccade_p=0.05):
        self.sigma, self.saccade_p = float(sigma_px), float(saccade_p)

    def offset(self):
        ox, oy = random.gauss(0, self.sigma), random.gauss(0, self.sigma)
        if random.random() < self.saccade_p:
            k = random.uniform(2.5, 6.0)
            ox, oy = ox * k, oy * k
        return ox, oy
