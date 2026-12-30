from helpers.config import get_settings

port = 5555
max_tasks = 10000
auto_refresh = True

basic_auth = [f"admin:{get_settings().CELERY_FLOWER_PASSWORD}"]
