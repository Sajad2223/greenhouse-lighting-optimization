import subprocess

for month in range(1, 13):
    print(f"{month:02}")
    for day in range(1, 29):
        #os.system(f"/home/pi/Documents/lighting/test_one_year/TestLighting.py {month:02} {day}")
        subprocess.Popen(f"/home/pi/Documents/lighting/test_one_year/TestLighting.py {month:02} {day}", shell=True)