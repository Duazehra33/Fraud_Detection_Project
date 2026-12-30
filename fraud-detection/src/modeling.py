import numpy as np
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from types import SimpleNamespace
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42

def build_search(X_train, y_train):
    """Compare four algorithms and tune them using stratified CV."""
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("selector", SelectKBest(score_func=f_classif, k="all")),
        ("classifier", LogisticRegression(max_iter=1500, class_weight="balanced"))
    ])

    candidates = [
        {
            "classifier": [LogisticRegression(max_iter=1500, class_weight="balanced")],
            "selector__k": [15, 20, "all"],
            "classifier__C": [0.1, 1.0, 5.0],
        },
        {
            "classifier": [DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE)],
            "selector__k": [15, 20, "all"],
            "classifier__max_depth": [4, 8, 14, None],
            "classifier__min_samples_leaf": [1, 3, 8],
        },
        {
            "classifier": [RandomForestClassifier(
                class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1
            )],
            "selector__k": [15, 20, "all"],
            "classifier__n_estimators": [120, 200],
            "classifier__max_depth": [8, 14, None],
            "classifier__min_samples_leaf": [1, 3],
        },
        {
            "classifier": [HistGradientBoostingClassifier(
                class_weight="balanced", random_state=RANDOM_STATE
            )],
            "selector__k": [15, 20, "all"],
            "classifier__max_iter": [100, 160],
            "classifier__learning_rate": [0.05, 0.1],
            "classifier__max_leaf_nodes": [15, 31],
        },
    ]

    # Tune on a stratified subset to keep cross-validation practical. The
    # winning pipeline is subsequently refitted on the full training split.
    if len(X_train) > 30000:
        sample_size = min(30000, len(X_train))
        rng = np.random.RandomState(RANDOM_STATE)
        selected = []
        y_array = np.asarray(y_train)
        for label in np.unique(y_array):
            indices = np.flatnonzero(y_array == label)
            take = max(1, int(round(sample_size * len(indices) / len(y_array))))
            selected.extend(rng.choice(indices, size=min(take, len(indices)), replace=False))
        selected = np.array(sorted(selected))
        X_tune = X_train.iloc[selected]
        y_tune = y_train.iloc[selected]
    else:
        X_tune, y_tune = X_train, y_train

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    # Run a separate search for each algorithm so every required model family
    # is guaranteed to be trained and represented in the comparison.
    searches = []
    all_rows = []
    for candidate in candidates:
        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=candidate,
            n_iter=2,
            scoring="average_precision",
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=1,
            refit=True,
            error_score="raise",
        )
        search.fit(X_tune, y_tune)
        searches.append(search)
        for row in search.cv_results_["params"]:
            pass
        results = __import__("pandas").DataFrame(search.cv_results_)
        results["model"] = candidate["classifier"][0].__class__.__name__
        all_rows.append(results)

    best_search = max(searches, key=lambda item: item.best_score_)
    combined_results = __import__("pandas").concat(all_rows, ignore_index=True)
    return SimpleNamespace(
        best_estimator_=best_search.best_estimator_,
        best_score_=best_search.best_score_,
        best_params_=best_search.best_params_,
        cv_results_=combined_results.to_dict(orient="list"),
    ), X_tune, y_tune
