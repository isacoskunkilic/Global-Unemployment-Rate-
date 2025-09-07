import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
import re
from sklearn import preprocessing as sk
from sklearn.preprocessing import StandardScaler
from scipy.stats import skew, pearsonr
pd.set_option("display.max_columns", None)
import gc



file_path = r"C:\Users\KOREKA\OneDrive\Masaüstü\global_unemployment_data.csv"
unemployment = pd.read_csv(file_path)

states_columns = unemployment.select_dtypes(include="object").columns.tolist()
unemployment_int_col = unemployment.select_dtypes(exclude="object").columns.tolist()

unemployment.drop("indicator_name", axis=1, inplace=True)

for x in unemployment_int_col:
    skew_value = stats.skew(unemployment[x].dropna().values)
    if abs(skew_value) > 1:
        unemployment[x] = unemployment[x].fillna(
            unemployment.groupby("country_name")[x].transform("median")
        )
    else:
        unemployment[x] = unemployment[x].fillna(
            unemployment.groupby("country_name")[x].transform("mean")
        )
    unemployment[x] = unemployment[x].fillna(unemployment[x].mean())
    Q1 = unemployment[x].quantile(0.25)
    Q3 = unemployment[x].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    unemployment = unemployment[(unemployment[x] >= lower_bound) & (unemployment[x] <= upper_bound)]

unemployment.drop_duplicates(inplace=True)

for n in unemployment_int_col:
    skew_valx = skew(unemployment[n], nan_policy='omit')
    if skew_valx > 1:
        if (unemployment[n] >= 0).all():
            unemployment[f"{n}_correction"] = np.log1p(unemployment[n])
    elif skew_valx < -1:
        unemployment[f"{n}_correction"] = np.cbrt(unemployment[n])

def clean_text(variable):
    variable = str(variable).lower()
    variable = re.sub(r"http\S+|www.\S+", "", variable)
    variable = re.sub(r"[^\w\s]", "", variable)
    variable = re.sub(r"\d+", "", variable)
    variable = re.sub(r"\s+", " ", variable).strip()
    return variable

states_columns = unemployment.select_dtypes(include="object").columns.tolist()
for m in states_columns:
    unemployment[m] = unemployment[m].apply(clean_text)

unemployment = unemployment.melt(
    id_vars=["country_name", "sex", "age_group", "age_categories"],
    value_vars=unemployment_int_col,
    var_name="year",
    value_name="unemployment_rate"
)

file = r"C:\Users\KOREKA\OneDrive\Masaüstü\states.xlsx"
states = pd.read_excel(file, header=None, engine="openpyxl")
states.columns = ["country", "subregion", "intermediary_region", "continent", "codes"]
states.drop("codes", axis=1, inplace=True)

states_columns=states.columns.tolist()

for o in states_columns:
    states[o] = states[o].apply(clean_text)
unemployment["year"]=unemployment["year"].astype(float)
unemployment_str_col=unemployment.select_dtypes(include="object")


for x in unemployment_str_col:
    unemployment[x]=unemployment[x].str.upper()

states[states_columns] = states[states_columns].apply(lambda x: x.str.upper())
states=states.rename(columns={"country":"country_name"})
merged_unemployment=pd.merge(unemployment, states, on="country_name", how="left")

print(stats.skew(merged_unemployment["unemployment_rate"], nan_policy="omit"))  # 0.924 so we don't need a log transformation and normalization



#Feature Engineering

#Very Low → < 5%                    #Those are the unemployment rate labels from World Bank however it is based on countries.
                                    #We should transform this dataset from country-level to continent-level
                                    # by applying certain statistical methods in order to make better inferences.”

#Low → 5 – 8%

#Moderate → 8 – 12%

#High → 12 – 20%

#Very High → > 20%


merged_unemployment_col=merged_unemployment.columns.tolist()
stats = ["mean", "median", "std", "min", "max"]
for stat in stats:
    colname = f"{stat}_rate"
    merged_unemployment[colname] = (
        merged_unemployment
        .groupby(["continent","age_categories"])["unemployment_rate"]
        .transform(stat)
        .round(1)   # 🔹
    )
merged_unemployment_str_col=merged_unemployment.select_dtypes(include="object").columns.tolist()
merged_unemployment_int_col=merged_unemployment.select_dtypes(exclude="object").columns.tolist()



from scipy import stats

def fill_skewed_group(df, group_cols, target_col):
    def fill_func(g):
        if g.dropna().empty:
            return g.fillna(0)   # hepsi NaN ise default 0
        if g.nunique(dropna=True) <= 1:
            return g.fillna(g.median())
        skewness = stats.skew(g.dropna())
        if abs(skewness) > 1:
            return g.fillna(g.median())
        else:
            return g.fillna(g.mean())
    return df.groupby(group_cols)[target_col].transform(fill_func)

for x in merged_unemployment_int_col:
    merged_unemployment[x] = fill_skewed_group(
        merged_unemployment, ["continent","age_categories"], x
    )

merged_unemployment = merged_unemployment.replace(["NaN", "NA", "na", ""], np.nan)
merged_unemployment.drop_duplicates(inplace=True)
merged_unemployment.drop("intermediary_region", axis=1, inplace=True)
merged_unemployment.drop("age_group", axis=1, inplace=True)
merged_unemployment.dropna(inplace=True)
merged_unemployment.reset_index(drop=True, inplace=True)


merged_unemployment["category"] = merged_unemployment.groupby(
    ["continent","age_categories","sex"]
)["unemployment_rate"].transform(
    lambda x: pd.qcut(x, 5, labels=["Very Low","Low","Moderate","High","Very High"])
)
print(merged_unemployment.head(5)) #age_categories



def wb_category(x):
    if x < 5: return "Very Low"
    elif x < 8: return "Low"
    elif x < 12: return "Moderate"
    elif x < 20: return "High"
    else: return "Very High"

merged_unemployment["wb_category"] = merged_unemployment["unemployment_rate"].apply(wb_category)

merged_unemployment = merged_unemployment.sort_values(
    by=["country_name", "sex", "age_categories", "year"]
)

merged_unemployment["yoy_change"] = merged_unemployment.groupby(
    ["country_name", "sex", "age_categories"]
)["unemployment_rate"].pct_change() * 100

merged_unemployment["year"] = merged_unemployment["year"].astype(int)


# Diğer numeric kolonları 1 ondalığa yuvarla (year hariç)
num_cols = merged_unemployment.select_dtypes(include=["float64","int64"]).columns.drop("year")
merged_unemployment[num_cols] = merged_unemployment[num_cols].round(1)

# ===================== EXPORT TO CSV =====================
output_path = r"C:\Users\KOREKA\OneDrive\Masaüstü\cleaned_unemployment.csv"

# CSV'ye kaydet (Power BI için temiz format)
merged_unemployment.to_csv(output_path, index=False, encoding="utf-8-sig")

h
