# LinkedIn Post

---

🔄 **Day 28 of ML: Manual Preprocessing vs ColumnTransformer — and why it matters more than you think**

When I started learning scikit-learn, preprocessing felt like the boring part — just clean the data and move on, right?

Then I noticed a bug in my own code.

---

I had a dataset with mixed feature types:
- 🔢 `age` → plain number
- 🌡️ `fever` → numerical with **missing values**
- 😷 `cough` → ordinal (Mild / Strong)
- 🧑 `gender` + 🏙️ `city` → categorical

The "manual" way? Preprocess each column separately, then stitch everything together with `np.concatenate`. It works. But I'd written this:

```python
x_test_fever = si.fit_transform(x_test[['fever']])  ❌
```

I re-fit the imputer on test data. The imputer learned a different mean from the test set. That's **data leakage** — and it's exactly the kind of subtle bug that doesn't throw an error but corrupts your model evaluation.

---

The fix is `ColumnTransformer`:

```python
transformer = ColumnTransformer(transformers=[
    ('impute',   SimpleImputer(),                               ['fever']),
    ('ordinal',  OrdinalEncoder(categories=[['Mild','Strong']]),['cough']),
    ('onehot',   OneHotEncoder(drop='first', sparse_output=False), ['gender','city'])
], remainder='passthrough')

transformer.fit_transform(x_train)  ✅
transformer.transform(x_test)       ✅
```

One object. Fit once on train. Transform both. No leakage. And it plugs directly into a `Pipeline`.

---

**What I learned from Day 28:**

✅ Manual preprocessing is great for understanding *what* is happening  
✅ ColumnTransformer is what you use in *actual* projects  
⚠️ The difference isn't just cleaner code — it's about preventing silent bugs that invalidate your entire evaluation

If you're learning ML, I'd suggest building the manual version first (so you deeply understand each step), then refactoring to ColumnTransformer. Best of both worlds.

---

🔗 Full notebook + dataset on GitHub → [link in comments]

#MachineLearning #ScikitLearn #DataPreprocessing #Python #MLEngineering #100DaysOfML #DataScience
