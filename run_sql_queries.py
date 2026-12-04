import sqlite3
import pandas as pd

connection = sqlite3.connect("data/tataplay.db")

with open("sql/queries.sql", "r") as file:
    sql_content = file.read()

queries = [
    query.strip()
    for query in sql_content.split(";")
    if query.strip()
]

print("Total SQL queries found:", len(queries))

for i, query in enumerate(queries, start=1):

    print(f"\n========== QUERY {i} RESULTS ==========")

    result = pd.read_sql_query(query, connection)

    print("Result shape:", result.shape)

    if i == 1:
        print(result.to_string(index=False))

    elif i == 2:
        print("Subscribers never successfully recharged:", len(result))
        print("Zero-tenure subscribers:", (result["tenure_months"] == 0).sum())

    elif i == 3:
        print("Top spender count by city:")
        print(
            result[result["rank_position"] == 1]
            .groupby("city")
            .size()
        )

    elif i == 4:
        print(result.to_string(index=False))

connection.close()

print("\nAll four SQL queries executed successfully!")