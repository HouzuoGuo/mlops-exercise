#!/usr/bin/env python

import mlflow
import json

# Prepare to run the script:
# 1. Download and install anaconda (e.g. wget https://repo.anaconda.com/archive/Anaconda3-2023.07-2-Linux-x86_64.sh)
# 2. Go to bash and run:
#    (base) howard@hzgl-dell-2109 /mnt/c/Users/guoho/Desktop/experimental/nannyml-scrutinise-my-temperature-model $ conda env create -f ./ambient-temperature-regression-20230826-AutoML89237cd4246/conda.yaml
#    This will take a couple of minutes.
# 3. Stay in bash and run:
#    (base) howard@hzgl-dell-2109 /mnt/c/Users/guoho/Desktop/experimental/nannyml-scrutinise-my-temperature-model $ conda activate project_environment
# 4. ./main.py and there you go!

# Fill in the useless fields - something went slightly wrong with AutoML when training the model.
# Don't worry, these fields are not among the top most important features.
useless_but_mandatory = {
    "Path": "path-does-not-matter-to-the-prediction",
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


def main():
    print("loading the model")
    # Feed mlflow the whole model output directory - don't feed it the model file alone.
    model = mlflow.pyfunc.load_model(
        "./ambient-temperature-regression-20230826-AutoML89237cd4246/"
    )
    print("model is now loaded")
    in_records = []
    with open("./iot-environment-sensing-records.jsonl", "r") as input:
        in_records = [json.loads(line) for line in input.readlines()]
        print(f"read {len(in_records)} records")
    # Run all records through the temperature inference model.
    counter = 0
    out_records = []
    for rec in in_records:
        with_inferred_temp = rec.copy()
        # The model otherwise complains about the extraneous column/field.
        del rec["ambient_temp_celcius"]
        # Fill in the unexpected, unimportant, but mandatory fields.
        rec.update(useless_but_mandatory)
        # A few pressure readings happened to be whole numbers. Because MLFlow won't convert them to float, here is the workaround.
        rec["ambient_pressure_hpa"] = float(rec["ambient_pressure_hpa"])
        prediction = model.predict(rec)
        # Q: is there a confidence / score coming through a regression model, similar to a classification model from the nannyML example?
        with_inferred_temp["predicted_temp"] = prediction[0]
        out_records.append(with_inferred_temp)
        counter += 1
        if counter % 100 == 0:
            print(f"predicted temperature for {counter} records")
    with open("./iot-environment-sensing-with-inferred-temp.jsonl", "w") as out:
        out.writelines([json.dumps(rec) + "\n" for rec in out_records])


if __name__ == "__main__":
    main()
