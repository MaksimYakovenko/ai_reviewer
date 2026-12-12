import psycopg

with psycopg.connect(
    host="127.0.0.1",
    port=5434,
    dbname="auto_ria",
    user="postgres",
    password="postgres"
) as conn:
    print("Connected successfully!")