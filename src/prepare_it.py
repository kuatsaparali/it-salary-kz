"""IT vacancies (Jul 2024 - Apr 2025) with structured features read from the text.

KZT only, at least 60,000 KZT a month (below that it is pay per shift). Split by time: train = Jul 2024 - Jan 2025,
val = Feb 2025, test = Mar - Apr 2025; reposts of an earlier text are removed from val and test.
Money amounts in the text are masked.
Features: role, level, work format, English level, skills (sk_*), city, experience, employment, gross, month.

Usage: python src/prepare_it.py data/raw/hh_kz_2024_2025.parquet data/it_prepared.parquet
"""
import html
import sys

import numpy as np
import pandas as pd

from features import IT_ROLES, SKILLS, english, level, work_format
from textclean import mask, strip_html

ORDER = ["July 2024", "August 2024", "September 2024", "October 2024", "November 2024",
         "December 2024", "January 2025", "February 2025", "March 2025", "April 2025"]

def main():
    df = pd.read_parquet(sys.argv[1], filters=[("professional_roles", "in", IT_ROLES)])
    log = {"rows": len(df)}
    df["month"] = df["period"].map({p: i for i, p in enumerate(ORDER)})
    df = df.sort_values("month", kind="stable").drop_duplicates("id")
    log["unique ids"] = len(df)
    df = df[df.currency == "KZT"].copy()
    log["KZT"] = len(df)
    df["salary"] = df[["salary_from", "salary_to"]].mean(axis=1)
    df = df[df.salary >= 60_000]   # below: pay per shift
    log["salary >= 60k"] = len(df)

    df["y"] = np.log(df.salary)
    df["title"] = df["name"].fillna("").map(html.unescape)
    df["skills"] = df.key_skills.fillna("")
    df["text"] = (df.title + ". " + df.skills + ". " + df.description.map(strip_html)).map(mask)
    df["role"], df["city"] = df.professional_roles, df.area.fillna("unknown")
    df["gross"] = df.gross.map({True: "True", False: "False"}).fillna("unknown")
    df["level"] = [level(a, b) for a, b in zip(df.title, df.text)]
    df["english"] = df.text.map(english)
    df["format"] = [work_format(a, b) for a, b in zip(df.schedule, df.text)]
    for k, p in SKILLS.items():
        df[f"sk_{k}"] = df.text.str.contains(p).astype(int)
    df["n_skills"] = df[[c for c in df if c.startswith("sk_")]].sum(axis=1)

    df["split"] = np.select([df.month <= 6, df.month == 7], ["train", "val"], "test")
    key = df.title.str.lower() + "||" + df.text.str.lower()
    first = key.map(key.groupby(key).apply(lambda k: df.loc[k.index, "month"].min()))
    first_split = np.select([first <= 6, first == 7], ["train", "val"], "test")
    df = df[(df.split == "train") | (df.split == first_split)]
    log["without reposts in val/test"] = len(df)

    keep = ["id", "title", "text", "role", "level", "format", "english", "city", "experience", "employment", "gross", "month", "n_skills",
            *[c for c in df if c.startswith("sk_")], "salary", "y", "split"]
    df[keep].to_parquet(sys.argv[2], index=False)

    print(log, df.split.value_counts().to_dict())
    print("median salary:", df.groupby("split").salary.median().to_dict(), "| above 1.5M:", int((df.salary > 1.5e6).sum()))
    for c in ["level", "format", "english"]:
        g = df.groupby(c).salary.agg(["size", "median"]).sort_values("median")
        print(f"\n{c}\n{g.to_string()}")
    print("\nno skills found:", round((df.n_skills == 0).mean(), 3), "| mean:", round(df.n_skills.mean(), 1))
    print(df[[c for c in df if c.startswith("sk_")]].sum().sort_values().to_dict())


if __name__ == "__main__":
    main()
