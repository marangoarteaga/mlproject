import os
import sys
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from src.exception import CustomException
from src.logger import logging


@dataclass
class DataIngestionConfig:
    train_data_path: str = os.path.join("artifacts", "train.csv")
    test_data_path: str = os.path.join("artifacts", "test.csv")
    raw_data_path: str = os.path.join("artifacts", "data.csv")


class DataIngestion:
    def __init__(self):
        self.ingestion_config = DataIngestionConfig()

    def initiate_ingest_data(self):
        logging.info("Entered the data ingestion method or component")
        try:
            df = pd.read_csv("notebooks/data/students_performance.csv")
            logging.info("Read the DataSet as DataFrame.")

            os.makedirs(
                os.path.dirname(self.ingestion_config.train_data_path), exist_ok=True
            )

            df.to_csv(
                self.ingestion_config.raw_data_path,
                index=False,
            )

            logging.info("Train Test Split initiated")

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

    obj = DataIngestion()

    print("Current working directory:", os.getcwd())
    print("Dataset exists:", os.path.exists("notebooks/data/students_performance.csv"))

    result = obj.initiate_ingest_data()

    print("Generated files:", result)
