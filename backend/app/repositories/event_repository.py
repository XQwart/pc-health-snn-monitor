class EventRepository(dict):
    def upsert(self, event):
        self[event["id"]] = event

    def newest(self):
        return sorted(
            self.values(), key=lambda event: event["started_at"], reverse=True
        )
