from sqlalchemy import create_engine, text

# adjust user/password if you changed them
engine = create_engine("postgresql+psycopg2://postgres:pmdAdmin@localhost:5433/pazgaz_db")

# test connection
with engine.begin() as conn:
    version = conn.execute(text("SELECT version();")).scalar()
    print("Connected to:", version)