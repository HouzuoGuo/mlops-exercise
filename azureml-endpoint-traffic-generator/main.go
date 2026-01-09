package main

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"log"
	"net/http"
	"sync"
	"time"

	"github.com/Azure/azure-sdk-for-go/sdk/messaging/azeventhubs"
)

// endpointKey is the bearer token used for authenticating model endpoint HTTP requests.
// To retrieve the endpoint key by:
// az login --use-device-code
// az configure --defaults workspace=model-perf-ml group=model-perf
// az ml online-endpoint get-credentials -n temperature-regression  -o tsv --query primaryKey
const endpointKey = ``

var httpClient = http.Client{}

// EventContent contains the properties of the IoT environment sensing event.
type EventContent struct {
	Properties EventProperties `json:"properties"`
}

type EventProperties struct {
	Reported EventReported `json:"reported"`
}

type EventReported struct {
	Decoded EventDecodedPayload `json:"decodedPayload"`
}

type EventDecodedPayload struct {
	AltitudeMetre     float64 `json:"ambient_altitude_metre"`
	HumidityPct       int     `json:"ambient_humidity_pct"`
	PressureHpa       float64 `json:"ambient_pressure_hpa"`
	TempCelcius       float64 `json:"ambient_temp_celcius"`
	BattMillivolt     int     `json:"batt_millivolt"`
	Cpu0ResetReason   int     `json:"cpu0_reset_reason"`
	Cpu1ResetReason   int     `json:"cpu1_reset_reason"`
	CpuWakeUpCause    int     `json:"cpu_wake_up_cause"`
	EspResetReason    int     `json:"esp_reset_reason"`
	HeapUsabeKb       int     `json:"heap_usage_kb"`
	IsBatteryCharging int     `json:"is_batt_charging"`
	LastRxSec         int     `json:"last_rx_sec"`
	PowerMilliamp     int     `json:"power_milliamp"`
	UptimeSec         int     `json:"uptime_sec"`
}

// EndpointRequest is a request of regression prediction for an AzureML deployed endpoint.
// See also: https://learn.microsoft.com/en-us/azure/machine-learning/how-to-deploy-mlflow-models-online-endpoints?view=azureml-api-2&tabs=cli#invoke-the-endpoint
type EndpointRequest struct {
	InputData InputData `json:"input_data"`
}
type InputData struct {
	Columns []string `json:"columns"`
	Data    [][]any  `json:"data"`
	Index   []int    `json:"index"`
}

// post a regression model endpoint request and retrieve the model prediction value.
func postModelRequest(body []byte) (float64, error) {
	reqCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(reqCtx, http.MethodPost, `https://temperature-regression.westeurope.inference.ml.azure.com/score`, bytes.NewReader(body))
	if err != nil {
		return 0, err
	}
	req.Header.Set("Authorization", "Bearer "+endpointKey)
	req.Header.Set("Accept", "application/json")
	req.Header.Set("Content-Type", "application/json")
	resp, err := httpClient.Do(req)
	if err != nil {
		return 0, err
	}
	respBody, err := io.ReadAll(resp.Body)
	if err != nil {
		return 0, err
	}
	log.Printf("model endpoint response: %s", string(respBody))
	var modelOutput []float64
	err = json.Unmarshal(respBody, &modelOutput)
	if err != nil || len(modelOutput) == 0 {
		return 0, err
	}
	return modelOutput[0], nil
}

// main continuously reads events coming through the event hub, redacts the temperature field, and sends the remaining fields to the production model for a prediction.
func main() {
	// https://portal.azure.com/#@guohouzuohotmail.onmicrosoft.com/resource/subscriptions/16c60a18-5443-433e-b7e8-09014f08e639/resourceGroups/hzgl-lora-communicator-iot/providers/Microsoft.EventHub/namespaces/evhubns-q7uk544x7yrn6/eventhubs/iot-sensing-telemetry/saskey
	// Event hub instance: iot-sensing-telemetry
	// Shared access policy: iot-sensing-telemetry
	connectionString := "Endpoint=sb://evhubns-q7uk544x7yrn6.servicebus.windows.net/;SharedAccessKeyName=all-powerful-client;SharedAccessKey=;EntityPath=iot-sensing-telemetry"
	// https://portal.azure.com/#@guohouzuohotmail.onmicrosoft.com/resource/subscriptions/16c60a18-5443-433e-b7e8-09014f08e639/resourceGroups/hzgl-lora-communicator-iot/providers/Microsoft.EventHub/namespaces/evhubns-q7uk544x7yrn6/eventhubs/iot-sensing-telemetry/consumergroups
	consumerGroup := "iot-hub-event-reader"
	consumerClient, err := azeventhubs.NewConsumerClientFromConnectionString(connectionString, "", consumerGroup, nil)

	if err != nil {
		log.Panic(err)
	}

	log.Print("getting hub properties")
	properties, err := consumerClient.GetEventHubProperties(context.Background(), nil)
	if err != nil {
		log.Panic(err)
	}
	log.Printf("hub properties: %+v", properties)

	partClients := make([]*azeventhubs.PartitionClient, 0)
	for _, partitionID := range properties.PartitionIDs {
		partClient, err := consumerClient.NewPartitionClient(partitionID, nil)
		if err != nil {
			log.Panic(err)
		}
		partClients = append(partClients, partClient)
	}

	wg := new(sync.WaitGroup)
	wg.Add(len(partClients))
	for _, client := range partClients {
		go func(client *azeventhubs.PartitionClient) {
			defer wg.Done()
			for {
				received, err := client.ReceiveEvents(context.Background(), 1, nil)
				if err != nil {
					log.Printf("partition client err: %v", err)
					return
				}
				for _, ev := range received {
					log.Printf("received event: %+v %q %+v", ev.EnqueuedTime, *ev.ContentType, string(ev.Body))
					var event EventContent
					if err := json.Unmarshal(ev.Body, &event); err != nil {
						log.Printf("failed to unmarshal event body: %v", err)
						continue
					}
					// Both environment sensing and RF sensing events come through the same event hub.
					// Take a look at uptime, if it's populated then I'm definitely looking at an environment sensing event.
					if event.Properties.Reported.Decoded.UptimeSec > 0 {
						log.Printf("environment sensing event: %+v", event)
					} else {
						log.Printf("not an environment sensing event")
						continue
					}
					// Redact the temperature, translate the live ("ground truth") into an input record for the production model endpoint for a prediction.
					predictionRequest := EndpointRequest{
						InputData: InputData{
							Columns: []string{
								"ambient_altitude_metre",
								"ambient_humidity_pct",
								"ambient_pressure_hpa",

								// "ambient_temp_celcius", // ask the regression model to predict this temperature reading.
								"batt_millivolt",
								"cpu0_reset_reason",
								"cpu1_reset_reason",

								"cpu_wake_up_cause",
								"esp_reset_reason",
								"heap_usage_kb",

								"is_batt_charging",
								"last_rx_sec",
								"power_milliamp",

								"uptime_sec",

								"Path",               // path does not really matter - it's only mandatory because it's auto-generated and fed into ML model.
								"hubName",            // hubName does not really matter as I've only configured a single Azure IoT hub.
								"deviceId",           // device ID matters, my IoT sensors are placed at different places around my home & office.
								"operationTimestamp", // time matters, it's going to be colder at night, example: 2023-08-15T08:33:10.0417414+00:00 (looks like RFC3339 to me)

								// I am quite unsure how these extra fields made themselves into the environment sensing model.
								"altitude",
								"bt_loudest_tx_mac",
								"bt_loudest_tx_rssi",

								"bt_num_devices",
								"gps_heading_deg",
								"gps_pos_age_sec",

								"gps_speed_kmh",
								"hdop",
								"latitude",

								"longitude",
								"sats",
								"wifi_inflight_pkt_data_len_all_chans",

								"wifi_inflight_pkts_all_chans",
								"wifi_loudest_tx_chan",
								"wifi_loudest_tx_mac",

								"wifi_loudest_tx_rssi",
							},
							Data: [][]any{
								{
									event.Properties.Reported.Decoded.AltitudeMetre,
									event.Properties.Reported.Decoded.HumidityPct,
									event.Properties.Reported.Decoded.PressureHpa,

									event.Properties.Reported.Decoded.BattMillivolt,
									event.Properties.Reported.Decoded.Cpu0ResetReason,
									event.Properties.Reported.Decoded.Cpu1ResetReason,

									event.Properties.Reported.Decoded.CpuWakeUpCause,
									event.Properties.Reported.Decoded.EspResetReason,
									event.Properties.Reported.Decoded.HeapUsabeKb,

									event.Properties.Reported.Decoded.IsBatteryCharging,
									event.Properties.Reported.Decoded.LastRxSec,
									event.Properties.Reported.Decoded.PowerMilliamp,

									event.Properties.Reported.Decoded.UptimeSec,

									"path-does-not-matter-to-the-prediction",
									"iothub-q7uk544x7yrn6",          // my one-and-only azure iot hub
									"communicator-1",                // this IoT sensor sits close to my apartment entrance door.
									time.Now().Format(time.RFC3339), // predict the temperature at now

									// The extra fields don't contribute a lot to the prediction, so just feed them some default values.
									0.0,
									"",
									0, // bt loudest tx rssi

									0,
									0.0,
									0, // gps pos age sec

									0.0,
									0,
									0.0, // latitude

									0.0,
									0,
									0, // wifi inflight packets data len all channels

									0,
									0,
									"", // wifiloudest tx mac

									0, // wifi loudest tx rssi
								},
							},
							Index: []int{0},
						},
					}
					requestBody, err := json.Marshal(predictionRequest)
					if err != nil {
						log.Panic(err)
					}
					predictedTempCelcius, err := postModelRequest(requestBody)
					log.Printf("temperature prediction inference request: %s, the predicted temperature is: %v, err: %v", string(requestBody), predictedTempCelcius, err)
				}
			}

		}(client)
	}
	wg.Wait()
}

/*
Sample environment sensing event coming through the IoT event hub - be aware that RF sensing and other events will use a differet payload format!
 {
    "version": 9064,
    "properties": {
        "reported": {
            "decodedPayload": {
                "ambient_altitude_metre": 28.94556,
                "ambient_humidity_pct": 41,
                "ambient_pressure_hpa": 1009.77813,
                "ambient_temp_celcius": 24.4913,
                "batt_millivolt": 4130,
                "cpu0_reset_reason": 12,
                "cpu1_reset_reason": 12,
                "cpu_wake_up_cause": 12,
                "esp_reset_reason": 4,
                "heap_usage_kb": 133,
                "is_batt_charging": 0,
                "last_rx_sec": 4897,
                "payload": [
                    33,
                    19,
                    33,
                    19,
                    0,
                    0,
                    133,
                    0,
                    34,
                    16,
                    87,
                    0,
                    0,
                    234,
                    94,
                    37,
                    0,
                    41,
                    149,
                    204,
                    4,
                    6,
                    220,
                    42,
                    44,
                    0,
                    12,
                    12,
                    12,
                    4
                ],
                "power_milliamp": 87,
                "uptime_sec": 4897
            },
            "lastSeenAt": "2023-08-25T08:02:27.756291014Z",
            "$metadata": {
                "$lastUpdated": "2023-08-25T08:02:27.8766407Z",
                "decodedPayload": {
                    "$lastUpdated": "2023-08-25T08:02:27.8766407Z",
                    "ambient_altitude_metre": {
                        "$lastUpdated": "2023-08-25T08:02:27.8766407Z"
                    },
                    "ambient_humidity_pct": {
                        "$lastUpdated": "2023-08-25T08:02:27.8766407Z"
                    },
                    "ambient_pressure_hpa": {
                        "$lastUpdated": "2023-08-25T08:02:27.8766407Z"
                    },
                    "ambient_temp_celcius": {
                        "$lastUpdated": "2023-08-25T08:02:27.8766407Z"
                    },
                    "batt_millivolt": {
                        "$lastUpdated": "2023-08-25T08:02:27.8766407Z"
                    },
                    "cpu0_reset_reason": {
                        "$lastUpdated": "2023-08-25T08:02:27.8766407Z"
                    },
                    "cpu1_reset_reason": {
                        "$lastUpdated": "2023-08-25T08:02:27.8766407Z"
                    },
                    "cpu_wake_up_cause": {
                        "$lastUpdated": "2023-08-25T08:02:27.8766407Z"
                    },
                    "esp_reset_reason": {
                        "$lastUpdated": "2023-08-25T08:02:27.8766407Z"
                    },
                    "heap_usage_kb": {
                        "$lastUpdated": "2023-08-25T08:02:27.8766407Z"
                    },
                    "is_batt_charging": {
                        "$lastUpdated": "2023-08-25T08:02:27.8766407Z"
                    },
                    "last_rx_sec": {
                        "$lastUpdated": "2023-08-25T08:02:27.8766407Z"
                    },
                    "payload": {
                        "$lastUpdated": "2023-08-25T08:02:27.8766407Z"
                    },
                    "power_milliamp": {
                        "$lastUpdated": "2023-08-25T08:02:27.8766407Z"
                    },
                    "uptime_sec": {
                        "$lastUpdated": "2023-08-25T08:02:27.8766407Z"
                    }
                },
                "lastSeenAt": {
                    "$lastUpdated": "2023-08-25T08:02:27.8766407Z"
                }
            },
            "$version": 9062
        }
    }
}
*/

/*
20230826 curl example:

curl -H "Authorization: Bearer " -X 'POST' 'https://temperature-regression.westeurope.inference.ml.azure.com/score' -H 'Accept: application/json' -H 'Content-Type: application/json' -d '{"input_data":{"columns":["ambient_altitude_metre","ambient_humidity_pct","ambient_pressure_hpa","batt_millivolt","cpu0_reset_reason","cpu1_reset_reason","cpu_wake_up_cause","esp_reset_reason","heap_usage_kb","is_batt_charging","last_rx_sec","power_milliamp","uptime_sec","Path","hubName","deviceId","operationTimestamp","altitude","bt_loudest_tx_mac","bt_loudest_tx_rssi","bt_num_devices","gps_heading_deg","gps_pos_age_sec","gps_speed_kmh","hdop","latitude","longitude","sats","wifi_inflight_pkt_data_len_all_chans","wifi_inflight_pkts_all_chans","wifi_loudest_tx_chan","wifi_loudest_tx_mac","wifi_loudest_tx_rssi"],"data":[[28.87295,42,1009.78686,4117,12,12,12,3,131,0,8700,62,8700,"path-does-not-matter-to-the-prediction","iothub-q7uk544x7yrn6","communicator-1","2023-08-26T12:32:01+01:00",0,"",0,0,0,0,0,0,0,0,0,0,0,0,"",0]],"index":[0]}}'
[24.2071662300279]
*/
