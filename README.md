# 🔄 Manual vs ColumnTransformer — Data Preprocessing in Scikit-learn

A hands-on comparison of two approaches to preprocessing mixed-type tabular data in scikit-learn: doing it **manually step-by-step** vs. using **`ColumnTransformer`** for a clean, pipeline-ready solution.

---

## 📁 Dataset

**`covid_toy.csv`** — A synthetic toy dataset with 100 rows simulating COVID patient data.

| Column | Type | Notes |
|---|---|---|
| `age` | Numerical | No missing values |
| `gender` | Categorical (Binary) | Male / Female |
| `fever` | Numerical | 10 missing values |
| `cough` | Ordinal | Mild / Strong |
| `city` | Categorical (Nominal) | Kolkata, Bangalore, Delhi, Mumbai |
| `has_covid` | Target | Yes / No |

---

## 🧪 What This Notebook Covers

### ✋ Manual Approach (Without ColumnTransformer)

Each feature is preprocessed independently and then concatenated:

- **`fever`** → `SimpleImputer` (mean strategy) to fill 10 missing values
- **`cough`** → `OrdinalEncoder` → `Mild=0`, `Strong=1`
- **`gender` + `city`** → `OneHotEncoder` with `drop='first'` to avoid multicollinearity
- **`age`** → Extracted as raw NumPy array (no transformation needed)
- Final step: `np.concatenate(...)` to assemble all arrays manually

### ⚡ ColumnTransformer Approach (With ColumnTransformer)

All transformations declared in a single object, applied in one call:

```python
from sklearn.compose import ColumnTransformer

transformer = ColumnTransformer(transformers=[
    ('tnf1', SimpleImputer(),                              ['fever']),
    ('tnf2', OrdinalEncoder(categories=[['Mild','Strong']]), ['cough']),
    ('tnf3', OneHotEncoder(sparse_output=False, drop='first'), ['gender', 'city'])
], remainder='passthrough')  # passes 'age' through untouched

transformer.fit_transform(x_train)
```

---

## ⚖️ Manual vs ColumnTransformer — Key Differences

| Aspect | Manual | ColumnTransformer |
|---|---|---|
| **Code length** | Verbose — one block per feature | Concise — single object |
| **Train/test consistency** | Easy to accidentally `fit` on test set | `fit` on train, `transform` on test — enforced |
| **Pipeline compatibility** | ❌ Not compatible with `sklearn.pipeline` | ✅ Plug directly into a `Pipeline` |
| **Column order** | You control it via `np.concatenate` | Transformer order defines column order; `remainder` columns appended last |
| **Reproducibility** | Tedious to reproduce consistently | Consistent by design |

> **Key Bug in Manual Code**: `x_test_fever = si.fit_transform(x_test[['fever']])` — the imputer is *re-fit* on test data, which is a data leakage mistake. With `ColumnTransformer`, you only call `fit_transform` on train and `transform` on test.

---

## 🛠️ Requirements

```bash
pip install numpy pandas scikit-learn
```

---

## 🚀 Usage

```bash
git clone https://github.com/MR-ROGUE01/manual-vs-columntransformer-data-preprocessing.git
cd manual-vs-columntransformer-data-preprocessing
jupyter notebook Day_28.ipynb
```

---

## 💡 Key Takeaway

Use `ColumnTransformer` in any real project. It's cleaner, safer (no leakage), and slots directly into a scikit-learn `Pipeline` — making your preprocessing reproducible and deployment-ready.
