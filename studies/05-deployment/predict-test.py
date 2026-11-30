import requests

record = {
 'species': 'warbler',
 'region': 'north_america',
 'habitat': 'mountain',
 'weather_condition': 'foggy',
 'migration_reason': 'feeding',
 'min_altitude_m': 322,
 'temperature_c': 26.4,
 'humidity_%': 17,
 'nesting_success': 'yes',
 'migration_start_month': 'mar',
 'migration_end_month': 'jun',
 'rest_stops': 8,
 'predator_sightings': 7,
 'tag_type': 'gps',
 'migrated_in_flock': 'no',
 'flock_size': 262,
 'food_supply_level': 'high',
 'migration_interrupted': 'yes',
 'tagged_by': 'researcher_b',
 'recovery_location_known': 'yes',
 'observation_quality': 'moderate'
}

url = "http://127.0.0.1:9696/predict"

response = requests.post(url, json=record).json()
print(response)

if (response["churn"] == True):
    print("sending promo")
else:
    print("not sending promo")

