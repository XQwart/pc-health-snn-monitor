import httpx


def create_knp_http_client(config, transport=None):
    return httpx.AsyncClient(
        base_url=config.knp_base_url,
        timeout=config.knp_timeout_s,
        trust_env=False,
        transport=transport,
    )
