
import pandas as pd
import sqlite3
import os

print("========== CREATING TATA PLAY DATABASE ==========")

# Load the three cleaned CSV files
subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")
plans = pd.read_csv("data/clean/plans.csv")

# Create database folder/path
os.makedirs("data", exist_ok=True)

connection = sqlite3.connect("data/tataplay.db")

# Save DataFrames as SQLite tables
subscribers.to_sql(
    "subscribers", connection, if_exists="replace", index=False
)

recharges.to_sql(
    "recharges", connection, if_exists="replace", index=False
)

plans.to_sql(
    "plans", connection, if_exists="replace", index=False
)

# Verify tables and row counts
cursor = connection.cursor()

print("\nDatabase tables:")
cursor.execute(
    "SELECT name FROM sqlite_master WHERE type='table'"
)
print(cursor.fetchall())

for table in ["subscribers", "recharges", "plans"]:
    cursor.execute(f"SELECT COUNT(*) FROM {table}")
    print(f"{table}: {cursor.fetchone()[0]} rows")

connection.close()

print("\nDatabase created successfully!")
print("Location: data/tataplay.db")
