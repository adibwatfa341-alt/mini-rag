## Migrations

The database URL comes from the `POSTGRES_*` values in `src/.env` or the environment,
so there is no password in `alembic.ini`.

```bash
cd src/models/db_schemes/minirag
alembic upgrade head
alembic revision --autogenerate -m "Add ..."
```
