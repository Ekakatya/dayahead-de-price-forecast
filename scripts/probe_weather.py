import requests

from dayahead.weather import PREVIOUS_URL

NAMES = ["wind_speed_10m", "wind_speed_80m", "wind_speed_120m", "shortwave_radiation"]
DAYS = ["2024-01-25", "2024-02-20", "2024-04-10", "2024-07-10", "2025-03-10"]

for model in ["icon_eu", "icon_seamless", "gfs_seamless"]:
    print(f"\n{model}   (10m / 80m / 120m / radiation)")
    for day in DAYS:
        response = requests.get(PREVIOUS_URL, timeout=60, params={
            "latitude": 54.5, "longitude": 9.2, "models": model,
            "start_date": day, "end_date": day,
            "hourly": ",".join(n + "_previous_day2" for n in NAMES)})
        if not response.ok:
            print(day, response.text[:120])
            continue
        hourly = response.json()["hourly"]
        print(day, [sum(x is not None for x in hourly[n + "_previous_day2"]) for n in NAMES])