from pyspark.sql import SparkSession
import requests
import zipfile
import os
from pyspark.sql.functions import col, lpad, concat, lit, to_date

url = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/Historical_Archives/08%202025%20Update/ftp/6_Portfolios_2x3_CSV.zip"

r = requests.get(url, allow_redirects=True)
with open(download_path, "wb") as f:
    f.write(r.content)


with zipfile.ZipFile(download_path, 'r') as z:
    csv_files = [f for f in z.namelist() if f.endswith(".csv")]
    if not csv_files:
        raise Exception("No CSV found inside ZIP!")
    csv_name = csv_files[0]
    z.extract(csv_name, extract_dir)

raw_csv_path = os.path.join(extract_dir, csv_name)


with open(raw_csv_path, "r", encoding="latin1") as fin, open(cleaned_csv, "w", encoding="utf-8") as fout:
    header_found = False
    for line in fin:
        if not header_found and ("," in line) and ("SMALL" in line.upper()):
            # capture header only after comma
            idx = line.find(",")
            header_line = line[idx+1:] if idx >= 0 else line
            fout.write("YYYYMM," + header_line.strip() + "\n")
            header_found = True
            continue
        if header_found and line.strip() != "":
            fout.write(line)

spark = SparkSession.builder.appName("KenFrench6Portfolios").getOrCreate()

df = (
    spark.read.option("header", "true")
              .option("inferSchema", "true")
              .option("ignoreLeadingWhiteSpace", "true")
              .option("ignoreTrailingWhiteSpace", "true")
              .csv(cleaned_csv)
)

#cleaning
from pyspark.sql import functions as F

df2=df
valid_pattern = r'^((18|19|20|21)\d{2}((0[1-9]|1[0-2]))?)$'

df2 = df2.withColumn( "valid", F.col("YYYYMM").rlike(valid_pattern))

# Add an index column
from pyspark.sql.window import Window

w = Window.orderBy(F.monotonically_increasing_id())
df2 = df2.withColumn("idx", F.row_number().over(w))
        

w = Window.orderBy(F.monotonically_increasing_id())
df = df.withColumn("idx", F.row_number().over(w))


split_points = [row.idx for row in df2.filter(~F.col("valid")).select("idx").collect()]
split_points = [0] + split_points + [df2.count()+1]

dfs = []

for i in range(len(split_points)-1):
    start = split_points[i]
    end = split_points[i+1]
    
    part = df.filter((F.col("idx") > start) & (F.col("idx") < end)) \
             .drop("valid", "idx")
    
    if part.count() > 0:
        dfs.append(part)
#removenulls
for i in range(len(dfs)):
    dfs[i]=dfs[i].dropna()
    

#getting 201707/2017 onwards
from pyspark.sql import functions as F
from pyspark.sql import types as T
import re

def _clean_col_name(name: str) -> str:
    if name is None:
        return name
    s = name.strip()
    s = re.sub(r"[^\w]+", "_", s)
    s = re.sub(r"^_+|_+$", "", s)
    return s

def format_and_filter_spark_df(df, yyyymm_col="YYYYMM"):
    original_cols = df.columns
    cleaned_cols = [_clean_col_name(c) for c in original_cols]
    rename_map = dict(zip(original_cols, cleaned_cols))

    for orig, clean in rename_map.items():
        if orig != clean:
            df = df.withColumnRenamed(orig, clean)

    cleaned_yyyymm = None
    for c in df.columns:
        if c.lower() == yyyymm_col.lower():
            cleaned_yyyymm = c
            break

    if cleaned_yyyymm is None:
        raise ValueError(f"Column '{yyyymm_col}' not found in DataFrame after cleaning. Available columns: {df.columns}")

    for c in df.columns:
        if c == cleaned_yyyymm:
            continue
        df = df.withColumn(c, F.when(F.col(c).isNull(), F.lit(None)).otherwise(F.col(c).cast("double")))

    df = df.withColumn("_yyyymm_str", F.trim(F.col(cleaned_yyyymm).cast("string")))
    df = df.withColumn("_len", F.length(F.col("_yyyymm_str")))

    cond1 = (F.col("_len") >= 6) & (F.substring(F.col("_yyyymm_str"), 1, 6).cast("int") >= F.lit(201707))
    cond2 = (F.col("_len") == 4) & (F.col("_yyyymm_str").cast("int") >= F.lit(2017))

    filtered = df.filter(cond1 | cond2)

    result = filtered.drop("_yyyymm_str", "_len")
    return result

def update_dfs_spark(dfs, yyyymm_col="YYYYMM"):
    if not isinstance(dfs, (list, tuple)):
        raise TypeError("dfs must be a list or tuple of Spark DataFrames")

    for i in range(len(dfs)):
        df = dfs[i]
        try:
            from pyspark.sql import DataFrame as SparkDF
            if not isinstance(df, SparkDF):
                raise TypeError(f"dfs[{i}] is not a PySpark DataFrame (type={type(df)}).")
        except Exception:
            pass
        dfs[i] = format_and_filter_spark_df(df, yyyymm_col=yyyymm_col)

    return dfs
updated_list = update_dfs_spark(dfs)

#title script
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.window import Window
import re

spark = SparkSession.builder.appName("extract_titles").getOrCreate()

df3 = df2


valid_pattern = r'^(?:18|19|20|21)\d{2}(?:0[1-9]|1[0-2])?$'

df3 = df3.withColumn("YYYYMM", F.col("YYYYMM").cast("string"))

df3 = df3.withColumn("valid", F.col("YYYYMM").rlike(valid_pattern))


w = Window.orderBy(F.monotonically_increasing_id())
df3 = df3.withColumn("idx", F.row_number().over(w))

rows = df3.select("idx", "YYYYMM", "valid").orderBy("idx").collect()

rows_list = [
    (r["idx"], "" if r["YYYYMM"] is None else r["YYYYMM"].strip(), bool(r["valid"]))
    for r in rows
]


titles = []
i = 0
n = len(rows_list)

while i < n:
    idx, text, valid = rows_list[i]

    if not valid:
        parts = []
        while i < n and not rows_list[i][2]:
            txt = rows_list[i][1].strip()
            if txt:
                parts.append(txt)
            i += 1

        title = " ".join(parts).strip()
        if not title:
            title = f"untitled_{len(titles)+1}"

        titles.append(title)

    else:
        i += 1
#making titles uniform
titles_final = titles
titles_final.insert(0,titles_final[0].replace('Equal','Value'))
titles_final.pop()
for i in range(len(titles_final)):
    if titles_final[i][:7]=='Average':
        titles_final[i]=titles_final[i].replace(" -- ","_")
        titles_final[i]=titles_final[i].replace(" ","_")
    elif titles_final[i][:14]=='For portfolios':
        titles_final[i]="Porfolio_Metric_"+str(i+1)
    else:
        titles_final[i]=titles_final[i].replace(" ","_")  
titles_final

#creating sqlite db to input filtered data
import sqlite3
import pandas as pd

conn = sqlite3.connect("mydb.db")

for i in range(len(titles_final)):
    pdf = dfs[i].coalesce(1).toPandas()
    pdf.to_sql(titles_final[i], conn, if_exists="replace", index=False)

conn.close()

conn = sqlite3.connect("mydb.db")
cursor = conn.cursor()

cursor.execute("SELECT * FROM Porfolio_Metric_10;")
tables = cursor.fetchall()

conn.close()
tables