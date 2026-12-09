import json
from pathlib import Path
import pandas as pd


def build_timergara_dataset(output_dir: str = ".") -> tuple[dict, pd.DataFrame]:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    profile = {
        "name": "Timergara",
        "district": "Lower Dir",
        "temporary_hq_for": "Central Dir",
        "province": "Khyber Pakhtunkhwa",
        "country": "Pakistan",
        "coordinates": {"latitude": 34.8265, "longitude": 71.8442},
        "elevation_m": 823,
        "elevation_ft": 2700,
        "city_population_2023_census": 47860,
        "tehsil_population_2023_census": 596173,
        "river": "Panjkora River",
        "river_bank": "east",
        "primary_language": "Pashto",
        "major_tribes": ["Yousafzai", "Utmankhel", "Ibrahimkhel"],
        "key_institutions": [
            "University of Dir",
            "Government Post Graduate College Timergara",
            "Government Girls Post Graduate College",
            "Abdul Wali Khan University Mardan (Campus)",
            "Virtual University of Pakistan (Campus)",
            "DHQ Hospital Timergara",
        ],
        "local_dishes": [
            "Beef Tikka",
            "Fish Tikka",
            "Chapli Kebab",
            "Lobya",
            "Saag",
            "Juwar Doday",
        ],
    }

    climate_rows = [
        {"month": "Jan", "avg_low_c": -4.0, "avg_high_c": 11.5, "season": "Winter Wet"},
        {"month": "Feb", "avg_low_c": -1.5, "avg_high_c": 14.0, "season": "Winter Wet"},
        {"month": "Mar", "avg_low_c": 3.5, "avg_high_c": 19.0, "season": "Spring"},
        {"month": "Apr", "avg_low_c": 8.5, "avg_high_c": 24.5, "season": "Spring"},
        {"month": "May", "avg_low_c": 13.5, "avg_high_c": 30.0, "season": "Pre-Monsoon"},
        {"month": "Jun", "avg_low_c": 18.0, "avg_high_c": 34.5, "season": "Summer Hot"},
        {"month": "Jul", "avg_low_c": 20.5, "avg_high_c": 35.5, "season": "Monsoon / Peak Summer"},
        {"month": "Aug", "avg_low_c": 19.5, "avg_high_c": 34.0, "season": "Monsoon / Peak Summer"},
        {"month": "Sep", "avg_low_c": 15.0, "avg_high_c": 30.5, "season": "Post-Monsoon"},
        {"month": "Oct", "avg_low_c": 9.0, "avg_high_c": 25.0, "season": "Autumn"},
        {"month": "Nov", "avg_low_c": 3.0, "avg_high_c": 18.5, "season": "Autumn"},
        {"month": "Dec", "avg_low_c": -2.5, "avg_high_c": 13.0, "season": "Winter Wet"},
    ]

    climate_df = pd.DataFrame(climate_rows)
    climate_df["mean_temp_c"] = ((climate_df["avg_low_c"] + climate_df["avg_high_c"]) / 2).round(1)

    with open(out_path / "timergara_profile.json", "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2, ensure_ascii=False)

    climate_df.to_csv(out_path / "timergara_climate.csv", index=False)
    return profile, climate_df


if __name__ == "__main__":
    profile, climate_df = build_timergara_dataset()
    print("Loaded profile for:", profile["name"], "-", profile["district"])
    print(climate_df.to_string(index=False))
