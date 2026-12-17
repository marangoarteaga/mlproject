import os
import sys
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from src.components.data_transformation import DataTransformation
from src.exception import CustomException
from src.logger import logging
from src.components.model_trainer import ModelTrainer


@dataclass
class DataIngestionConfig:
    train_data_path: str = os.path.join("artifacts", "train.csv")
    test_data_path: str = os.path.join("artifacts", "test.csv")
    raw_data_path: str = os.path.join("artifacts", "data.csv")


class DataIngestion:
    def __init__(self):
        self.ingestion_config = DataIngestionConfig()

    def initiate_ingest_data(self):
        logging.info("Entered the data ingestion method or component.")
        try:
            df = pd.read_csv("notebooks/data/students_performance.csv")

            df.columns = (
                df.columns.str.strip()
                .str.lower()
                .str.replace(r"[\s/]+", "_", regex=True)
            )

            logging.info(f"Dataset columns: {df.columns.tolist()}")
            logging.info("Read the DataSet as DataFrame.")

            os.makedirs(
                os.path.dirname(self.ingestion_config.train_data_path), exist_ok=True
            )

            df.to_csv(
                self.ingestion_config.raw_data_path,
                index=False,
            )

            logging.info("Train Test Split initiated.")

            train_set, test_set = train_test_split(df, test_size=0.2, random_state=42)

            train_set.to_csv(
                self.ingestion_config.train_data_path,
                index=False,
            )
            test_set.to_csv(
                self.ingestion_config.test_data_path,
                index=False,
            )

            logging.info("Ingestion of the data is completed.")

            return (
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path,
            )
        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    print("Executing Data Ingestion component")

    print("Current working directory:", os.getcwd())

    dataset_path = "notebooks/data/students_performance.csv"

    print("Dataset exists:", os.path.exists(dataset_path))

    # Step 1: Data Ingestion
    obj = DataIngestion()

    train_data, test_data = obj.initiate_ingest_data()

    print("Data Ingestion completed.")

    # Step 2: Data Transformation
    data_transformation = DataTransformation()

    train_arr, test_arr, preprocessor_path = (
        data_transformation.initiate_data_transformation(
            train_data,
            test_data,
        )
    )
    print("Data Transformation completed.")

    print("Training array shape:", train_arr.shape)
    print("Testing array shape:", test_arr.shape)
    print("Preprocessor saved at:", preprocessor_path)

    # Step 3: Model Training
    modeltrainer = ModelTrainer()
    r2_score = modeltrainer.initiate_model_trainer(
        train_arr, 
        test_arr,
    )
    print("Model Training completed.")
    print(f"Best model R2 score: {r2_score}")

