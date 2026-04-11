export MODEL_ID=m-23ea759c5c67469291a14bbc5fe11e75
export RUN_ID=190ce39859f74e49be6b3c105d864b42

# Build the MLflow model serving image.
docker-compose -f docker-compose-build.yml build --push