"""Drive coroutines that never truly suspend, without creating an event loop."""


def run_immediately(coroutine):
    try:
        coroutine.send(None)
    except StopIteration as stop:
        return stop.value
    raise AssertionError("The coroutine unexpectedly suspended.")


def drain(async_generator):
    """Collect every item from an async generator whose awaits never suspend."""
    items = []
    while True:
        try:
            async_generator.__anext__().send(None)
        except StopIteration as stop:
            items.append(stop.value)
        except StopAsyncIteration:
            return items
