"""
This is the end-to-end ML pipeline.
The objective of this is to predict if a machine is due for maintenance to prevent failures at critcal junctures during production runs. 
Help build an alert system that can identfy when a machine is due for maintenance, minimizing any unscheduled machine downtime.

"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import utils as u

df = pd.read_csv("data/proj_machine_readings.csv")
print(df.head(2))