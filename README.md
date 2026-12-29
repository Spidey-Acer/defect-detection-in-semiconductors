# Classifying fault patterns on generated wafer maps

Can a convolutional network beat a simple linear model on generated wafer maps as background faults increase? Network accuracy fell from **77.89% to 30.67%** (276 of 900), below the linear baseline, which fell from **68.56% to 33.89%**.

![Network predictions on paired generated maps](figures/generated-answers.png)

A die is one chip site. Loc denotes a localized patch of faults. Each pair of bars counts the network’s answers for the same maps before and after increasing background faults. The network called 113 maps Random under standard conditions and 570 with more background faults. Only 100 of the 900 maps are Random.

On the standard generated maps, the network reached **77.89%** accuracy (701 of 900) and the linear baseline reached 68.56%. With more background faults, the network dropped **47.22 percentage points** to **30.67%** (276 of 900), below the linear baseline at **33.89%**. The simulation keeps the wafer masks, patterns and labels fixed. Higher background also reduces contrast. These results say nothing about performance in a real factory.

## Run

From the project folder in an active Python environment, install the pinned dependencies and run the notebook and tests.

```sh
python -m pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=1200 --inplace defect-detection-semi.ipynb
python -m pytest -q
```

[Open the notebook with saved outputs](defect-detection-semi.ipynb).

## Data and credit

All maps come from [the generator](src/wafers.py). For a separate real-data evaluation, obtain WM-811K from [its Kaggle listing](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map) and check the dataset licence there. The notebook outlines a lot-based evaluation. Pattern names follow Wu, Jang and Chen’s [wafer map study](https://doi.org/10.1109/TSM.2014.2364237).
