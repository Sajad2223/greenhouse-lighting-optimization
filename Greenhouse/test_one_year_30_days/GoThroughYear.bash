#!/bin/bash

# Outer loop: Months (01 to 12)
for (( month=1; month<=12; month++ ))
do
    # Inner loop: Days (1 to 28)
    for (( day=1; day<=28; day++ ))
    do
        # Execute Python script with month and day as arguments
        python3 /home/pi/Documents/lighting/test_one_year_30_days/TestLighting.py $month $day
    done
done