"""MMLU CSV loading, subject merging, task formatting, and answer parsing."""
import glob
import os
import pandas as pd
from typing import Union, List, Literal, Any, Dict
import numpy as np
from abc import ABC

from topoevo.config import dataset_dir


HIGH_SCHOOL_SUBJECTS = {
    "high_school_biology",
    "high_school_chemistry",
    "high_school_computer_science",
    "high_school_european_history",
    "high_school_geography",
    "high_school_government_and_politics",
    "high_school_macroeconomics",
    "high_school_mathematics",
    "high_school_microeconomics",
    "high_school_physics",
    "high_school_psychology",
    "high_school_statistics",
    "high_school_us_history",
    "high_school_world_history",
}


class MMLUDataset(ABC):
    """Load and expose MMLU CSV files from the configured data directory."""

    def __init__(self,
        split: Union[Literal['dev'], Literal['val'], Literal['test']],
        subset: Literal['all', 'high_school'] = 'all',
        ) -> None:
        """Load and merge subject CSV files for the requested split."""
        self._split = split
        self._subset = subset
        data_path = dataset_dir("MMLU") / "data" / self._split
        self._total_df: pd.DataFrame = self._load_data(data_path, subset=subset)

    @staticmethod
    def get_domain() -> str:
        """Return the dataset identifier."""
        return 'mmlu'

    @staticmethod
    def _load_data(
        data_path: Union[str, os.PathLike[str]],
        subset: Literal['all', 'high_school'] = 'all',
        ) -> pd.DataFrame:
        """Scan CSV files, merge their rows, and shuffle with a fixed seed."""
        csv_paths = glob.glob(os.path.join(os.fspath(data_path), "*.csv"))
        csv_paths = sorted(csv_paths)
        if subset == "high_school":
            csv_paths = [path for path in csv_paths if _subject_from_path(path) in HIGH_SCHOOL_SUBJECTS]
        print("Number of topics: ", len(csv_paths))
        if not csv_paths:
            raise FileNotFoundError(
                f"No MMLU CSV files found under '{data_path}'. Configure "
                "TOPOEVO_MMLU_DATA_DIR or TOPOEVO_DATA_ROOT."
            )

        names = ['question', 'A', 'B', 'C', 'D', 'correct_answer']

        total_df = pd.DataFrame(columns=names)
        for path in csv_paths:
            single_df = pd.read_csv(path, header=None,
                            names=names,encoding='utf-8')
            total_df = pd.concat([total_df, single_df])

        total_df = total_df.reset_index(drop=True)

        # Pseudorandom shuffle
        rng = np.random.default_rng(0)
        total_df = total_df.reindex(rng.permutation(total_df.index))

        print("Total number of questions: ", len(total_df))

        return total_df

    @property
    def split(self) -> str:
        """Return the current split name."""
        return self._split

    @property
    def subset(self) -> str:
        """Return the current subset name."""
        return self._subset

    def __len__(self) -> int:
        """Return the total number of samples."""
        return len(self._total_df)

    def __getitem__(self, index: int) -> pd.DataFrame:
        """Return the record at ``index`` as a pandas series."""
        record = self._total_df.iloc[index]
        assert isinstance(record, pd.DataFrame) or isinstance(record, pd.Series)
        return record

    @staticmethod
    def record_to_input(record: pd.DataFrame) -> Dict[str, Any]:
        """Format one row as a question with four answer options."""
        demo_question = (
            f"{record['question']}\n"
            f"Option A: {record['A']}\n"
            f"Option B: {record['B']}\n"
            f"Option C: {record['C']}\n"
            f"Option D: {record['D']}\n"
            )
        input_dict = {"task": demo_question}
        return input_dict

    def postprocess_answer(self, answer: Union[str, List[str]]) -> str:
        """Extract a single option letter from model output."""
        if isinstance(answer, list):
            if len(answer) > 0:
                answer = answer[0]
            else:
                answer = ""
        if not isinstance(answer, str):
            raise Exception("Expected string")
        if len(answer) > 0:
            ans_pos = answer.find("answer is")
            if ans_pos != -1:
                answer = answer[ans_pos+len("answer is"):].strip(":").strip().strip("Option").strip()
            answer = answer[0] # Try to format the answer by taking the first letter
        return answer

    @staticmethod
    def record_to_target_answer(record: pd.DataFrame) -> str:
        """Return the gold option letter."""
        correct_answer = record['correct_answer']
        assert isinstance(correct_answer, str), (
            f"String expected but got {correct_answer} "
            f"of type {type(correct_answer)} (2)" \
            f" record={record}")
        return correct_answer


def _subject_from_path(path: str) -> str:
    name = os.path.basename(path)
    for suffix in ("_dev.csv", "_val.csv", "_test.csv"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return os.path.splitext(name)[0]
