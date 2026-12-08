from ..schemas.stream_events import envelope


class StreamBroadcaster:
    def __init__(self):
        self.listeners = set()

    def publish(self, kind, payload):
        message = envelope(kind, payload)
        for q in tuple(self.listeners):
            if q.full():
                self.listeners.remove(q)
                while not q.empty():
                    q.get_nowait()
                q.put_nowait(None)
            else:
                q.put_nowait(message)
