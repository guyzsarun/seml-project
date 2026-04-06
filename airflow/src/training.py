from sklearn.linear_model import SGDClassifier

def train_model(X, y):
    model = SGDClassifier(
        loss="log_loss",
        random_state=42,
        max_iter=1000,
        tol=1e-3
    )
    model.fit(X, y)
    return model
