#!/usr/bin/env python

from azure.storage.blob import BlobServiceClient

import json
import itertools
import mlflow
import pandas as pd
from IPython.display import display


def main():
    # https://portal.azure.com/#@guohouzuohotmail.onmicrosoft.com/resource/subscriptions/16c60a18-5443-433e-b7e8-09014f08e639/resourceGroups/hzgl-lora-communicator-iot/providers/Microsoft.Storage/storageAccounts/communicator0storage/overview
    blob_client = BlobServiceClient.from_connection_string(
        "BlobEndpoint=https://communicator0storage.blob.core.windows.net/;QueueEndpoint=https://communicator0storage.queue.core.windows.net/;FileEndpoint=https://communicator0storage.file.core.windows.net/;TableEndpoint=https://communicator0storage.table.core.windows.net/;SharedAccessSignature=sv=2022-11-02&ss=bfqt&srt=sco&sp=rwdlacupiytfx&se=2027-02-01T00:06:09Z&st=2023-08-26T15:06:09Z&spr=https&sig=ZEAdASFvHdY6YRDCRYJVx4nYzndPHfoPjtgN6xaEkjo%3D"
    )
    container_client = blob_client.get_container_client(
        "iot-environment-sensing-telemetry"
    )
    # IoT environment sensing telemetry records are stored in communicator-*, each blob has exactly one telemetry record formatted in JSON.
    blob_list = container_client.list_blobs(
        name_starts_with="iothub-q7uk544x7yrn6/communicator-"
    )
    records = []
    # Download the first N environment sensing records
    print("downloading, this may take a minute or two.")
    counter = 0
    for blob in itertools.islice(blob_list, 10000):
        blob_client = container_client.get_blob_client(blob.name)
        downloaderpath = blob_client.download_blob()
        record = json.loads(downloaderpath.readall())
        records.append(record)
        counter += 1
        if counter % 100 == 0:
            print(f"downloaded {counter} records")

    # Validate that the records can be successfully loaded into pd.
    df = pd.DataFrame(records)
    print(f"got {len(records)} records, here is a small sample:")
    display(df.head())
    #    ambient_altitude_metre  ambient_humidity_pct  ambient_pressure_hpa  ambient_temp_celcius  ...  uptime_sec        deviceId               hubName                 operationTimestamp
    # 0               -19.38596                    46            1015.58056              23.90130  ...        5622  communicator-1  iothub-q7uk544x7yrn6  2023-08-15T07:47:51.9335001+00:00
    # 1               -19.92698                    46            1015.64575              23.94129  ...        5984  communicator-1  iothub-q7uk544x7yrn6  2023-08-15T07:53:54.1276186+00:00
    # 2               -19.91996                    46            1015.64489              23.94129  ...        6165  communicator-1  iothub-q7uk544x7yrn6  2023-08-15T07:56:55.5716644+00:00
    # 3               -20.98184                    46            1015.77270              23.93129  ...        6346  communicator-1  iothub-q7uk544x7yrn6  2023-08-15T07:59:56.5160093+00:00
    # 4               -20.82126                    46            1015.75329              23.92130  ...        6527  communicator-1  iothub-q7uk544x7yrn6  2023-08-15T08:02:57.7348064+00:00
    with open("./iot-environment-sensing-records.jsonl", "w") as out:
        out.writelines([json.dumps(rec) + "\n" for rec in records])


if __name__ == "__main__":
    main()
