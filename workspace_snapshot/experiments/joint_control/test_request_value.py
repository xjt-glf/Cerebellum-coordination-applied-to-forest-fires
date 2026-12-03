import unittest

from .request_value import BurstyLink
from ..mac_gate.latency import Latency


class LinkTest(unittest.TestCase):
    def test_transport_only_and_shared_private_noise(self):
        ordinary=Latency(94)
        weak=BurstyLink(94,2)
        for t in range(0,600,9):
            frame={'t':t,'U':[[0,30,45,300]]}
            pred=weak.public(frame)
            a=ordinary.sample(frame,ordinary.public(frame))
            b=weak.sample(frame,pred)
            self.assertEqual((a['compute'],a['gateway'],a['failure']),(b['compute'],b['gateway'],b['failure']))
            self.assertGreater(b['network'],a['network'])
            self.assertGreaterEqual(b['delay'],a['delay'])

    def test_unannounced_link_is_private(self):
        a=BurstyLink(17,2)
        b=BurstyLink(17,2)
        frame={'t':39,'U':[[0,30,45,300]]}
        b.bad[39:]=~a.bad[39:]
        self.assertEqual(a.public(frame),b.public(frame))
        self.assertNotEqual(a.sample(frame,a.public(frame))['delay'],b.sample(frame,b.public(frame))['delay'])
