"""Synthetic distance-dependent latency with private noise and public prediction."""
import hashlib
import numpy as np


class Latency:
    def __init__(self, seed):
        self.seed = int(seed)
        rng = np.random.default_rng(seed)
        self.network = np.zeros(601, dtype=int)
        self.server = np.zeros(601, dtype=int)
        for arr in [self.network, self.server]:
            for t in range(1, 601):
                previous = arr[t-1]
                arr[t] = 1-previous if rng.random() < (.10 if previous else .02) else previous

    def public(self, frame):
        t = frame['t']
        distances = [float(np.hypot(u[1], u[2]-50)) for u in frame['U']]
        available = [i for i,u in enumerate(frame['U']) if u[3] > 0 and distances[i] <= 120]
        gateway = min(available, key=lambda i:(distances[i], i)) if available else None
        # Public link announcement refreshed every 10 ticks. Server queue is hidden.
        q = float(self.network[(t//10)*10] * 6)
        z = distances[gateway]/50 if gateway is not None else 0
        rng = np.random.default_rng(813789)  # independent of private request samples
        server = (rng.random(4096) < 1/6) * 12
        compute = np.maximum(1, 6 + server + rng.normal(0, 1, 4096))
        delays = np.ceil(1 + 2*z*z + 2*q + rng.exponential(.25, (2,4096)).sum(0) + compute)
        failure = float(np.clip(.01+.15*(distances[gateway]/120)**4,.01,.30)) if gateway is not None else 1.
        return dict(station=[0,50], uplink_range=120, distances=distances, gateway=gateway,
                    available=gateway is not None, network_queue=q, announcement_age=t%10,
                    mean=float(delays.mean()), p50=float(np.quantile(delays,.5)),
                    p90=float(np.quantile(delays,.9)), p_timeout=float((delays>40).mean()),
                    p_failure=failure, prediction='public_network_last_announcement_server_stationary_prior')

    def sample(self, frame, prediction):
        assert prediction['available']
        t, g = frame['t'], prediction['gateway']
        key = f'{self.seed}:{t}:{g}:service-v1'
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'little'))
        d = prediction['distances'][g]
        net = 1 + 2*(d/50)**2 + 12*self.network[t] + rng.exponential(.25,2).sum()
        compute = max(1., 6 + 12*self.server[t] + rng.normal())
        return dict(delay=int(np.ceil(net+compute)), failure=bool(rng.random()<prediction['p_failure']),
                    network=float(net), compute=float(compute), gateway=g)


def timing(t, delay, failure=False):
    wait = min(delay, 40, 600-t)
    returned = t+delay < 600 and delay <= 40
    return dict(wait=wait, accepted=returned and not failure,
                status='terminal' if t+wait>=600 else 'timeout' if delay>40 else 'failure' if failure else 'success',
                formal_steps=min(20,600-t-wait))
