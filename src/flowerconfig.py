from helpers.config import get_settings

port = 5555
max_tasks = 10000
auto_refresh = True

password = get_settings().CELERY_FLOWER_PASSWORD
if not password:
    raise SystemExit("Set CELERY_FLOWER_PASSWORD: Flower can stop tasks and workers")

basic_auth = [f"admin:{password}"]
