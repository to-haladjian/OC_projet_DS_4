import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder


##############################################################################
#        Utility functions for preprocessing data for model training         #
##############################################################################

def apply_preprocessing_pipeline(X, y, scaler=None, encoder=None):
    """
    Apply preprocessing pipeline to the dataset, including train-test split,
    scaling, and encoding. Returns processed train and test sets.
    """

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=0.2, random_state=42)

    y_train = y_train.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    cat_features = X_train.select_dtypes(include='object').columns
    num_features = X_train.select_dtypes(include='number').columns

    encoder_instance = (
        encoder(drop='first', handle_unknown='ignore')
        if encoder is not None and issubclass(encoder, OneHotEncoder)
        else encoder() if encoder is not None
        else None
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", scaler(), num_features),
            ("cat", encoder_instance, cat_features),
        ]
    )

    preprocessor.fit(X_train)

    X_train_processed = preprocessor.transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    cat_columns = (
        preprocessor
        .named_transformers_["cat"]
        .get_feature_names_out(cat_features)
    )
    feature_names = list(num_features) + list(cat_columns)

    df_train_processed = pd.DataFrame(X_train_processed, columns=feature_names)
    df_test_processed = pd.DataFrame(X_test_processed, columns=feature_names)

    return df_train_processed, df_test_processed, y_train, y_test


def plot_correlation_matrix(df, method='pearson', high_corr_threshold=0.8):
    corr = df.corr(method=method)
    plt.figure(figsize=(30, 30))
    sns.heatmap(corr, annot=True, cmap="coolwarm")
    plt.title(f"{method.capitalize()} Correlation Matrix (Training Data Only)")
    plt.show()

    high_corr_p = (corr.abs() > high_corr_threshold) & (corr != 1.0)
    pairs_p = [(corr.columns[i], corr.columns[j], corr.iloc[i, j])
            for i in range(len(corr)) for j in range(i)
            if high_corr_p.iloc[i, j]]
    print(f"Paires fortement corrélées ({method.capitalize()}, |r| > {high_corr_threshold}) :")
    display(pd.DataFrame(pairs_p, columns=["Variable 1", "Variable 2", "Correlation"]).sort_values("Correlation", key=abs, ascending=False))

