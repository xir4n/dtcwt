class Pyramid:
    def __init__(self, lowpass, highpasses, scales=None, metadata=None):
        self.lowpass = lowpass
        self.highpasses = tuple(highpasses)
        self.scales = None if scales is None else tuple(scales)
        self.metadata = metadata or {}
