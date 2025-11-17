import yaml
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy import text



def connect_postgres():
    # adjust user/password if you changed them
    engine = create_engine("postgresql+psycopg2://postgres:pmdAdmin@localhost:5433/pazgaz_db")

    # test connection
    with engine.begin() as conn:
        version = conn.execute(text("SELECT version();")).scalar()
        print("Connected to:", version)
    return engine    



def load_schema(path):
    p = Path(path)  # path can be str or Path
    with p.open("r", encoding="utf-8") as f:
        schema = yaml.safe_load(f)
    cols = schema.get("columns", schema)    
    return cols


def create_table_from_schema(
    engine,
    schema_map: dict[str, str],            # column -> logical type (text/int/float/bool/date/datetime)
    *,
    table_name: str = "calls",
    schema_name: str = "public",
    id_col: str | None = None,             # None -> no surrogate PK column created
    natural_pk: str | None = None,         # optional UNIQUE column (e.g., "קריאה")
    if_not_exists: bool = True,
) -> None:
    """Create a Postgres table using the schema_map; optionally adds an identity PK and optional UNIQUE."""

    PG_TYPE_MAP = {
        "text": "TEXT",
        "int": "BIGINT",
        "float": "DOUBLE PRECISION",
        "bool": "BOOLEAN",
        "date": "DATE",
        "datetime": "TIMESTAMPTZ",
    }

    def q(ident: str) -> str:
        ident = str(ident).replace('"', '""')
        return f'"{ident}"'

    cols_sql: list[str] = []

    # ✅ Only add an identity column if id_col is not None
    if id_col is not None:
        cols_sql.append(f'{q(id_col)} BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY')

    # Add all schema columns
    for col, logical in schema_map.items():
        pg_type = PG_TYPE_MAP[logical]
        cols_sql.append(f"{q(col)} {pg_type}")

    ine = " IF NOT EXISTS" if if_not_exists else ""
    ddl = f"""
    CREATE TABLE{ine} {q(schema_name)}.{q(table_name)} (
        {", ".join(cols_sql)}
    );
    """

    with engine.begin() as conn:
        conn.execute(text(ddl))

        # ✅ Only create UNIQUE if you actually want קריאה to be unique
        if natural_pk and (natural_pk in schema_map):
            uq_name = f"{table_name}_uniq_{natural_pk}"
            conn.execute(text(f"""
            DO $$
            BEGIN
            IF NOT EXISTS (
                SELECT 1
                FROM   pg_constraint c
                JOIN   pg_namespace n ON n.oid = c.connamespace
                WHERE  c.conname = :uq_name AND n.nspname = :schema_name
            ) THEN
                ALTER TABLE {q(schema_name)}.{q(table_name)}
                ADD CONSTRAINT {q(uq_name)} UNIQUE ({q(natural_pk)});
            END IF;
            END $$;
            """), {"uq_name": uq_name, "schema_name": schema_name})
