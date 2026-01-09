#!/usr/bin/env python

import mlflow

# Prepare to run the script:
# 1. Download and install anaconda (e.g. wget https://repo.anaconda.com/archive/Anaconda3-2023.07-2-Linux-x86_64.sh)
# 2. Go to bash and run:
#    (base) howard@hzgl-dell-2109 /mnt/c/Users/guoho/Desktop/experimental/mlflow-model-ad-hoc-usage $ conda env create -f ./ambient-temperature-regression-20230826-AutoML89237cd4246/conda.yaml
#    This will take a couple of minutes.
# 3. Stay in bash and run:
#    (base) howard@hzgl-dell-2109 /mnt/c/Users/guoho/Desktop/experimental/mlflow-model-ad-hoc-usage $ conda activate project_environment
# 4. ./main.py and there you go!


def main():
    # Feed mlflow the whole model output directory - don't feed it the model file alone.
    model = mlflow.pyfunc.load_model(
        "./ambient-temperature-regression-20230826-AutoML89237cd4246/"
    )
    noon = {
        "ambient_altitude_metre": 28.87295,
        "ambient_humidity_pct": 42,
        "ambient_pressure_hpa": 1009.78686,
        # "ambient_temp_celcius": 24.94129, # the actual temperature coming from IOT hub
        "batt_millivolt": 4117,
        "cpu0_reset_reason": 12,
        "cpu1_reset_reason": 12,
        "cpu_wake_up_cause": 12,
        "esp_reset_reason": 3,
        "heap_usage_kb": 131,
        "is_batt_charging": 0,
        "last_rx_sec": 8700,
        "power_milliamp": 62,
        "uptime_sec": 8700,
        "Path": "path-does-not-matter-to-the-prediction",
        "deviceId": "communicator-1",
        "hubName": "iothub-q7uk544x7yrn6",
        "operationTimestamp": "2023-08-26T12:32:01+01:00",
        "altitude": 0.0,
        "bt_loudest_tx_mac": "",
        "bt_loudest_tx_rssi": 0.0,
        "bt_num_devices": 0.0,
        "gps_heading_deg": 0.0,
        "gps_pos_age_sec": 0.0,
        "gps_speed_kmh": 0.0,
        "hdop": 0.0,
        "latitude": 0.0,
        "longitude": 0.0,
        "sats": 0.0,
        "wifi_inflight_pkt_data_len_all_chans": 0.0,
        "wifi_inflight_pkts_all_chans": 0.0,
        "wifi_loudest_tx_chan": 0.0,
        "wifi_loudest_tx_mac": "",
        "wifi_loudest_tx_rssi": 0.0,
    }

    late_afternoon = {
        "ambient_altitude_metre": 28.87295,
        "ambient_humidity_pct": 42,
        "ambient_pressure_hpa": 1009.78686,
        # "ambient_temp_celcius": xxxxxxxxxxxxxxxx
        "batt_millivolt": 4117,
        "cpu0_reset_reason": 12,
        "cpu1_reset_reason": 12,
        "cpu_wake_up_cause": 12,
        "esp_reset_reason": 3,
        "heap_usage_kb": 131,
        "is_batt_charging": 0,
        "last_rx_sec": 8700,
        "power_milliamp": 62,
        "uptime_sec": 8700,
        "Path": "path-does-not-matter-to-the-prediction",
        "deviceId": "communicator-1",
        "hubName": "iothub-q7uk544x7yrn6",
        "operationTimestamp": "2023-08-26T17:00:00+01:00",  # other parameters are identical to noon, the time is 5PM though.
        "altitude": 0.0,
        "bt_loudest_tx_mac": "",
        "bt_loudest_tx_rssi": 0.0,
        "bt_num_devices": 0.0,
        "gps_heading_deg": 0.0,
        "gps_pos_age_sec": 0.0,
        "gps_speed_kmh": 0.0,
        "hdop": 0.0,
        "latitude": 0.0,
        "longitude": 0.0,
        "sats": 0.0,
        "wifi_inflight_pkt_data_len_all_chans": 0.0,
        "wifi_inflight_pkts_all_chans": 0.0,
        "wifi_loudest_tx_chan": 0.0,
        "wifi_loudest_tx_mac": "",
        "wifi_loudest_tx_rssi": 0.0,
    }

    midnight = {
        "ambient_altitude_metre": 28.87295,
        "ambient_humidity_pct": 42,
        "ambient_pressure_hpa": 1009.78686,
        # "ambient_temp_celcius": xxxxxxxxxxxxxxxx
        "batt_millivolt": 4117,
        "cpu0_reset_reason": 12,
        "cpu1_reset_reason": 12,
        "cpu_wake_up_cause": 12,
        "esp_reset_reason": 3,
        "heap_usage_kb": 131,
        "is_batt_charging": 0,
        "last_rx_sec": 8700,
        "power_milliamp": 62,
        "uptime_sec": 8700,
        "Path": "path-does-not-matter-to-the-prediction",
        "deviceId": "communicator-1",
        "hubName": "iothub-q7uk544x7yrn6",
        "operationTimestamp": "2023-08-26T02:00:00+01:00",  # other parameters are identical to noon, the time is midnight.
        "altitude": 0.0,
        "bt_loudest_tx_mac": "",
        "bt_loudest_tx_rssi": 0.0,
        "bt_num_devices": 0.0,
        "gps_heading_deg": 0.0,
        "gps_pos_age_sec": 0.0,
        "gps_speed_kmh": 0.0,
        "hdop": 0.0,
        "latitude": 0.0,
        "longitude": 0.0,
        "sats": 0.0,
        "wifi_inflight_pkt_data_len_all_chans": 0.0,
        "wifi_inflight_pkts_all_chans": 0.0,
        "wifi_loudest_tx_chan": 0.0,
        "wifi_loudest_tx_mac": "",
        "wifi_loudest_tx_rssi": 0.0,
    }

    for future in [noon, late_afternoon, midnight]:
        print(f"prediction for {future} is {model.predict(future)}")


if __name__ == "__main__":
    main()

# 20230826 - the prediction for noon is [24.78642704]
#
# Model output:
# prediction for {'ambient_altitude_metre': 28.87295, 'ambient_humidity_pct': 42, 'ambient_pressure_hpa': 1009.78686, 'batt_millivolt': 4117, 'cpu0_reset_reason': 12, 'cpu1_reset_reason': 12, 'cpu_wake_up_cause': 12, 'esp_reset_reason': 3, 'heap_usage_kb': 131, 'is_batt_charging': 0, 'last_rx_sec': 8700, 'power_milliamp': 62, 'uptime_sec': 8700, 'Path': 'path-does-not-matter-to-the-prediction', 'deviceId': 'communicator-1', 'hubName': 'iothub-q7uk544x7yrn6', 'operationTimestamp': '2023-08-26T12:32:01+01:00', 'altitude': 0.0, 'bt_loudest_tx_mac': '', 'bt_loudest_tx_rssi': 0.0, 'bt_num_devices': 0.0, 'gps_heading_deg': 0.0, 'gps_pos_age_sec': 0.0, 'gps_speed_kmh': 0.0, 'hdop': 0.0, 'latitude': 0.0, 'longitude': 0.0, 'sats': 0.0, 'wifi_inflight_pkt_data_len_all_chans': 0.0, 'wifi_inflight_pkts_all_chans': 0.0, 'wifi_loudest_tx_chan': 0.0, 'wifi_loudest_tx_mac': '', 'wifi_loudest_tx_rssi': 0.0} is [24.20716623]
# prediction for {'ambient_altitude_metre': 28.87295, 'ambient_humidity_pct': 42, 'ambient_pressure_hpa': 1009.78686, 'batt_millivolt': 4117, 'cpu0_reset_reason': 12, 'cpu1_reset_reason': 12, 'cpu_wake_up_cause': 12, 'esp_reset_reason': 3, 'heap_usage_kb': 131, 'is_batt_charging': 0, 'last_rx_sec': 8700, 'power_milliamp': 62, 'uptime_sec': 8700, 'Path': 'path-does-not-matter-to-the-prediction', 'deviceId': 'communicator-1', 'hubName': 'iothub-q7uk544x7yrn6', 'operationTimestamp': '2023-08-26T17:00:00+01:00', 'altitude': 0.0, 'bt_loudest_tx_mac': '', 'bt_loudest_tx_rssi': 0.0, 'bt_num_devices': 0.0, 'gps_heading_deg': 0.0, 'gps_pos_age_sec': 0.0, 'gps_speed_kmh': 0.0, 'hdop': 0.0, 'latitude': 0.0, 'longitude': 0.0, 'sats': 0.0, 'wifi_inflight_pkt_data_len_all_chans': 0.0, 'wifi_inflight_pkts_all_chans': 0.0, 'wifi_loudest_tx_chan': 0.0, 'wifi_loudest_tx_mac': '', 'wifi_loudest_tx_rssi': 0.0} is [25.28624968]
# prediction for {'ambient_altitude_metre': 28.87295, 'ambient_humidity_pct': 42, 'ambient_pressure_hpa': 1009.78686, 'batt_millivolt': 4117, 'cpu0_reset_reason': 12, 'cpu1_reset_reason': 12, 'cpu_wake_up_cause': 12, 'esp_reset_reason': 3, 'heap_usage_kb': 131, 'is_batt_charging': 0, 'last_rx_sec': 8700, 'power_milliamp': 62, 'uptime_sec': 8700, 'Path': 'path-does-not-matter-to-the-prediction', 'deviceId': 'communicator-1', 'hubName': 'iothub-q7uk544x7yrn6', 'operationTimestamp': '2023-08-26T02:00:00+01:00', 'altitude': 0.0, 'bt_loudest_tx_mac': '', 'bt_loudest_tx_rssi': 0.0, 'bt_num_devices': 0.0, 'gps_heading_deg': 0.0, 'gps_pos_age_sec': 0.0, 'gps_speed_kmh': 0.0, 'hdop': 0.0, 'latitude': 0.0, 'longitude': 0.0, 'sats': 0.0, 'wifi_inflight_pkt_data_len_all_chans': 0.0, 'wifi_inflight_pkts_all_chans': 0.0, 'wifi_loudest_tx_chan': 0.0, 'wifi_loudest_tx_mac': '', 'wifi_loudest_tx_rssi': 0.0} is [24.31613153]
#
# The prediction is identical to the model deployed to the online endpoint:
# curl -H "Authorization: Bearer PiSnEJcfooU2RWE6hGT0oPKJtutjxf9e" -X 'POST' 'https://temperature-regression.westeurope.inference.ml.azure.com/score' -H 'Accept: application/json' -H 'Content-Type: application/json' -d '{"input_data":{"columns":["ambient_altitude_metre","ambient_humidity_pct","ambient_pressure_hpa","batt_millivolt","cpu0_reset_reason","cpu1_reset_reason","cpu_wake_up_cause","esp_reset_reason","heap_usage_kb","is_batt_charging","last_rx_sec","power_milliamp","uptime_sec","Path","hubName","deviceId","operationTimestamp","altitude","bt_loudest_tx_mac","bt_loudest_tx_rssi","bt_num_devices","gps_heading_deg","gps_pos_age_sec","gps_speed_kmh","hdop","latitude","longitude","sats","wifi_inflight_pkt_data_len_all_chans","wifi_inflight_pkts_all_chans","wifi_loudest_tx_chan","wifi_loudest_tx_mac","wifi_loudest_tx_rssi"],"data":[[28.87295,42,1009.78686,4117,12,12,12,3,131,0,8700,62,8700,"path-does-not-matter-to-the-prediction","iothub-q7uk544x7yrn6","communicator-1","2023-08-26T12:32:01+01:00",0,"",0,0,0,0,0,0,0,0,0,0,0,0,"",0]],"index":[0]}}'
# [24.2071662300279]
