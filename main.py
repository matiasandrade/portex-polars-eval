# %%
import polars as pl
from sklearn.datasets import load_diabetes, load_iris, load_wine

# %%
iris_df = pl.DataFrame(load_iris().data, schema=load_iris().feature_names)
wine_df = pl.DataFrame(load_wine().data, schema=load_wine().feature_names)

# %%
iris_df.head(20)

# %%
iris_df.select([
    *[pl.col(col).mean().alias(f"{col}_mean") for col in iris_df.columns],
    *[pl.col(col).std().alias(f"{col}_std") for col in iris_df.columns]
])

# %%

# EVAL 1: Aggregating - Calculate the mean and std of each column
iris_df = pl.DataFrame(load_iris().data, schema=load_iris().feature_names)
agg_stats = iris_df.select([
    pl.all().mean().suffix("_mean"),
    pl.all().std().suffix("_std")
])
print("Mean and Std of features:")
print(agg_stats)

# EVAL 2: Rename columns - Give shorter or snake_case names
renamed_df = iris_df.rename({
    'sepal length (cm)': 'sepal_length',
    'sepal width (cm)': 'sepal_width',
    'petal length (cm)': 'petal_length',
    'petal width (cm)': 'petal_width'
})
print("\nColumns after renaming:")
print(renamed_df.columns)

# EVAL 3: Fix data types - convert some columns to integer (for demonstration)
int_df = iris_df.with_columns([
    pl.col('sepal length (cm)').cast(pl.Int32),
    pl.col('sepal width (cm)').cast(pl.Int32)
])
print("\nDtypes after casting:")
print(int_df.dtypes)




# %%
wine_df

# %%
## OPUS ones

# Calculate mean sepal length for flowers where petal length > 4, otherwise calculate mean petal length
result = iris_df.select(
    pl.when(pl.col("petal length (cm)") > 4)
    .then(pl.col("sepal length (cm)"))
    .otherwise(pl.col("petal length (cm)"))
    .mean()
    .alias("conditional_mean")
)

print(result)

# %%
# Calculate both means separately and combine
result = iris_df.select(
    pl.when(pl.col("petal length (cm)") > 4)
    .then(pl.col("sepal length (cm)").mean())
    .otherwise(pl.col("petal length (cm)").mean())
    .alias("conditional_mean")
)

print(result)

# %%
# Create ratio used to identify flowers

# Create morphological indices used in botanical classification\n
result = iris_df.with_columns([
    # Petal-to-sepal length ratio (flower proportionality)
    (pl.col("petal length (cm)") / pl.col("sepal length (cm)")).alias("petal_sepal_length_ratio"),
    # Aspect ratio of petals (indicates petal shape)
    (pl.col("petal length (cm)") / pl.col("petal width (cm)")).alias("petal_aspect_ratio"),
    # Aspect ratio of sepals
    (pl.col("sepal length (cm)") / pl.col("sepal width (cm)")).alias("sepal_aspect_ratio"),
    # Petal area approximation (size indicator)
    (pl.col("petal length (cm)") * pl.col("petal width (cm)")).alias("petal_area_approx"),
])

print(result.select(["petal_aspect_ratio", "sepal_aspect_ratio", "petal_area_approx"]).head(10))


# %%
# Rolling statistics
# Calculate 5-row rolling mean and standard deviation for sepal length

result = iris_df.select([
    pl.col("sepal length (cm)"),
    pl.col("sepal length (cm)")
        .rolling_mean(window_size=5)
        .alias("rolling_mean_5"),
    pl.col("sepal length (cm)")
        .rolling_std(window_size=5)
        .alias("rolling_std_5")
])

print(result.head(10))
# shape: (10, 3)
# ┌───────────────────┬────────────────┬───────────────┐
# │ sepal length (cm) ┆ rolling_mean_5 ┆ rolling_std_5 │
# │ ---               ┆ ---            ┆ ---           │
# │ f64               ┆ f64            ┆ f64           │
# ╞═══════════════════╪════════════════╪═══════════════╡
# │ 5.1               ┆ null           ┆ null          │
# │ 4.9               ┆ null           ┆ null          │
# │ 4.7               ┆ null           ┆ null          │
# │ 4.6               ┆ null           ┆ null          │
# │ 5.0               ┆ 4.86           ┆ 0.207364      │
# │ 5.4               ┆ 4.92           ┆ 0.311448      │
# │ 4.6               ┆ 4.86           ┆ 0.343511      │
# │ 5.0               ┆ 4.92           ┆ 0.334664      │
# │ 4.4               ┆ 4.88           ┆ 0.389872      │
# │ 4.9               ┆ 4.86           ┆ 0.384708      │
# └───────────────────┴────────────────┴───────────────┘

# %%
# Create quartile bins for sepal length and sort by sepal length (cm) in descending order

result = iris_df.with_columns(
    pl.col("sepal length (cm)")
    .qcut(4, labels=["Q1", "Q2", "Q3", "Q4"])
    .alias("sepal_length_quartile")
)

print(result.sort("sepal length (cm)", descending=True).select(["sepal length (cm)", "sepal_length_quartile"]))
# shape: (150, 2)
# ┌───────────────────┬───────────────────────┐
# │ sepal length (cm) ┆ sepal_length_quartile │
# │ ---               ┆ ---                   │
# │ f64               ┆ cat                   │
# ╞═══════════════════╪═══════════════════════╡
# │ 7.9               ┆ Q4                    │
# │ 7.7               ┆ Q4                    │
# │ 7.7               ┆ Q4                    │
# │ 7.7               ┆ Q4                    │
# │ 7.7               ┆ Q4                    │
# │ …                 ┆ …                     │
# │ 4.5               ┆ Q1                    │
# │ 4.4               ┆ Q1                    │
# │ 4.4               ┆ Q1                    │
# │ 4.4               ┆ Q1                    │
# │ 4.3               ┆ Q1                    │
# └───────────────────┴───────────────────────┘


# %%
# "answer": "**Solution: Use expressions to create ratios and combined features**
# Create multiple derived features in one pass

result = iris_df.with_columns([
    # Ratio features
    (pl.col("sepal length (cm)") / pl.col("sepal width (cm)")).alias("sepal_ratio"),
    (pl.col("petal length (cm)") / pl.col("petal width (cm)")).alias("petal_ratio"),
    
    # Area approximations (assuming elliptical shape)
    (pl.col("sepal length (cm)") * pl.col("sepal width (cm)") * 3.14159 / 4).alias("sepal_area"),
    (pl.col("petal length (cm)") * pl.col("petal width (cm)") * 3.14159 / 4).alias("petal_area"),
    # 
    # # Total flower size
    (pl.col("sepal length (cm)") + pl.col("petal length (cm)")).alias("total_length"),
    ])
    
print(result.select(["sepal_ratio", "petal_ratio", "sepal_area", "petal_area", "total_length"]).head())

# shape: (5, 5)
# ┌──────────────┬─────────────┬────────────┬────────────┬──────────────┐
# │ sepal_ratio  ┆ petal_ratio ┆ sepal_area ┆ petal_area ┆ total_length │
# │ ---          ┆ ---         ┆ ---        ┆ ---        ┆ ---          │
# │ f64          ┆ f64         ┆ f64        ┆ f64        ┆ f64          │
# ╞══════════════╪═════════════╪════════════╪════════════╪══════════════╡
# │ 1.457143     ┆ 7.0         ┆ 14.028285  ┆ 0.219911   ┆ 6.5          │
# │ 1.633333     ┆ 7.0         ┆ 11.564633  ┆ 0.219911   ┆ 6.3          │
# │ 1.46875      ┆ 6.5         ┆ 11.826991  ┆ 0.203662   ┆ 6.0          │
# │ 1.483871     ┆ 7.5         ┆ 11.212389  ┆ 0.235619   ┆ 6.1          │
# │ 1.388889     ┆ 7.0         ┆ 14.137155  ┆ 0.219911   ┆ 6.4          │
# └──────────────┴─────────────┴────────────┴────────────┴──────────────┘


# %%
iris_df = iris_df.with_columns(pl.lit(load_iris().target).alias("species"))

# %%
#`.rank()` with `.over()` for grouped ranking

# Different ranking methods:
# # method="average" - Average of ranks for ties
# # method="min" - Minimum rank for ties
# # method="max" - Maximum rank for ties  
# # method="dense" - Dense ranking (no gaps)
# # method="ordinal" - Ordinal (1, 2, 3, 4... no ties)

iris_df = iris_df.with_columns(pl.lit(load_iris().target).alias("species"))

# Rank flowers within each species by sepal length
result = iris_df.with_columns(
    pl.col("sepal length (cm)")
        .rank(method="dense", descending=True)
        .over("species")
        .alias("sepal_length_rank_within_species")
    ).sort(["species", "sepal_length_rank_within_species"])
    
print(result.select(["species", "sepal length (cm)", "sepal_length_rank_within_species"]))

# shape: (150, 3)
# ┌─────────┬───────────────────┬─────────────────────────────────┐
# │ species ┆ sepal length (cm) ┆ sepal_length_rank_within_speci… │
# │ ---     ┆ ---               ┆ ---                             │
# │ i64     ┆ f64               ┆ u32                             │
# ╞═════════╪═══════════════════╪═════════════════════════════════╡
# │ 0       ┆ 5.8               ┆ 1                               │
# │ 0       ┆ 5.7               ┆ 2                               │
# │ 0       ┆ 5.7               ┆ 2                               │
# │ 0       ┆ 5.5               ┆ 3                               │
# │ 0       ┆ 5.5               ┆ 3                               │
# │ …       ┆ …                 ┆ …                               │
# │ 2       ┆ 5.8               ┆ 18                              │
# │ 2       ┆ 5.8               ┆ 18                              │
# │ 2       ┆ 5.7               ┆ 19                              │
# │ 2       ┆ 5.6               ┆ 20                              │
# │ 2       ┆ 4.9               ┆ 21                              │
# └─────────┴───────────────────┴─────────────────────────────────┘



