from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def train_model(vec):

    X = vec.drop('is_fraud', axis=1)

    y = vec['is_fraud']


    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )
    )


    model = DecisionTreeClassifier(
        random_state=42
    )


    model.fit(X_train, y_train)


    return model, X_test, y_test