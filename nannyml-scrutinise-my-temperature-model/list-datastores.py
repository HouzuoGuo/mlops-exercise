#!/usr/bin/env python

import azureml.core
from azureml.core import Workspace
from azure.ai.ml import MLClient
from azure.identity import DefaultAzureCredential

subscription_id = "16c60a18-5443-433e-b7e8-09014f08e639"
resource_group = "model-perf"
workspace_name = "model-perf-ml"
workspace_region = "westeurope"


def main():
    print("Azure ML core library version:", azureml.core.VERSION)
    ml_client = MLClient(
        credential=DefaultAzureCredential(),
        subscription_id=subscription_id,
        resource_group_name=resource_group,
        workspace_name=workspace_name,
    )
    ws = Workspace(subscription_id, resource_group, workspace_name)
    print(f"Workspace default data store: {ws.get_default_datastore()}")
    print(f"All data stores: {ws.datastores}")
    # https://ml.azure.com/data/datastore/iot0communicator0environment0sensing/edit?wsid=/subscriptions/16c60a18-5443-433e-b7e8-09014f08e639/resourcegroups/model-perf/providers/Microsoft.MachineLearningServices/workspaces/model-perf-ml&tid=29a48596-2183-4a83-af20-232c3ece31c9
    # iot_data_store = Datastore.get(ws, "iot0communicator0environment0sensing")
    # data_asset = ml_client.data.get(name="iot-environment-sensing-data", version="1")


if __name__ == "__main__":
    main()
